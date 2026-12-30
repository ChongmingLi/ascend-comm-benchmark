#!/usr/bin/env python3
"""Private AICPU benchmark deployment protocol. No source-tree synchronization."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import uuid


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def command(args, timeout=120):
    result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'{shlex.join(map(str, args))}: exit {result.returncode}\n{result.stdout}')
    return result.stdout


def dependencies(binary):
    output = command(['ldd', str(binary)])
    if 'not found' in output:
        raise RuntimeError(f'unresolved dependency for {binary}: {output}')
    paths = set()
    for line in output.splitlines():
        value = line.partition('=>')[2].strip() if '=>' in line else line.strip()
        value = value.split(' (', 1)[0].strip()
        if value.startswith('/'):
            paths.add(value)
    if not paths:
        raise RuntimeError(f'cannot identify dynamic dependencies for {binary}: {output}')
    return {p: digest(p) for p in sorted(paths)}


def transfer(args, log):
    # Loaded only on the controller; remote serialized agents need no new module.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'hccl_benchmark_transport', Path(__file__).with_name('benchmark_transport.py'))
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    return transport.run_rsync(args, log, timeout=600)


def roots(config):
    # Lock shared API installation separately from the runtime scripts/binaries.
    result = [Path(config['repo']) / '.benchmark-runtime.lock']
    if config['api']:
        result.append(Path(config['vendor']).parent / '.benchmark-custom-op.lock')
    if config['hccl']:
        result.append(Path(config['hccl_root']) / '.benchmark-hccl-bin.lock')
    return result


def host_identity():
    """Linux identity; unsupported/inaccessible identity is never considered dead."""
    try:
        return {'host': platform.node(),
                'machine': Path('/etc/machine-id').read_text().strip(),
                'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                'pidns': os.readlink('/proc/self/ns/pid')}
    except OSError:
        return {'host': platform.node()}


def read_process(pid):
    # comm may contain spaces and parentheses. Fields after its final ')' start at state.
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return {'state': fields[0], 'pgid': int(fields[2]), 'start': fields[19]}


def process_identity(pid, endpoint):
    identity = dict(host_identity(), pid=pid, endpoint=endpoint)
    try:
        identity.update(read_process(pid))
    except (OSError, ValueError, IndexError):
        pass
    return identity


def process_table_visible():
    # hidepid can silently omit other users' processes, making an empty group inconclusive.
    try:
        for line in Path('/proc/mounts').read_text().splitlines():
            fields = line.split()
            if len(fields) >= 4 and fields[1] == '/proc':
                return not any(option.startswith('hidepid=') and option not in ('hidepid=0', 'hidepid=off')
                               for option in fields[3].split(','))
    except OSError:
        pass
    return False


def local_process_status(identity):
    try:
        here = host_identity()
        if any(not identity.get(k) or identity[k] != here.get(k) for k in ('host', 'machine')):
            return 'unknown'
        if not identity.get('boot') or not here.get('boot'):
            return 'unknown'
        if identity['boot'] != here['boot']:
            return 'dead'  # same machine, previous boot
        if identity.get('pidns') != here.get('pidns') or not identity.get('start'):
            return 'unknown'
        try:
            process = read_process(identity['pid'])
        except FileNotFoundError:
            process = None
        if process and process['start'] == identity['start'] and process['state'] not in ('Z', 'X'):
            return 'alive'
        if not process_table_visible():
            return 'unknown'
        # A dead parent may leave compilers, installers or MPI children running.
        # A reused group ID is conservatively treated as busy as well.
        for entry in Path('/proc').iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                child = read_process(int(entry.name))
            except FileNotFoundError:
                continue
            if child['pgid'] == identity['pgid'] and child['state'] not in ('Z', 'X'):
                return 'busy'
        return 'dead'
    except (OSError, ValueError, KeyError, IndexError):
        return 'unknown'


def process_status(identity):
    if not isinstance(identity, dict):
        return 'unknown'
    if identity.get('host') == platform.node():
        return local_process_status(identity)
    endpoint = identity.get('endpoint')
    if not endpoint or endpoint.startswith('-'):
        return 'unknown'
    # Query the original host, never interpret its PID in another machine's /proc.
    source = globals().get('AGENT_SOURCE') or Path(__file__).read_text()
    remote = 'python3 -c ' + shlex.quote(source) + ' --process-status'
    try:
        result = subprocess.run(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', endpoint, remote],
            input=json.dumps(identity), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=15)
        if result.returncode == 0:
            for line in reversed(result.stdout.splitlines()):
                if line.startswith('PROCESS_STATUS='):
                    status = line.partition('=')[2]
                    return status if status in ('alive', 'busy', 'dead') else 'unknown'
    except (OSError, subprocess.TimeoutExpired):
        pass
    return 'unknown'


@contextmanager
def lock_guard(lock):
    # This inode must never be deleted: concurrent reclaimers must flock the same file.
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.with_name(lock.name + '.guard').open('a') as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)


def read_owner(lock):
    try:
        owner = json.loads((lock / 'owner').read_text())
        if isinstance(owner, dict) and owner.get('version') == 2:
            return owner
    except (OSError, ValueError):
        pass
    return None


def inactive_markers(lock):
    for active in lock.glob('active-*'):
        try:
            identity = json.loads(active.read_text())
        except (OSError, ValueError):
            return False
        if process_status(identity) != 'dead':
            return False
    return True


def acquire_one(config, lock):
    # Caller holds the persistent guard across inspection, reclaim and creation.
    controller = config.get('controller')
    if controller and process_status(controller) in ('dead', 'busy'):
        raise RuntimeError('deployment controller has exited; refusing late lock acquisition')
    if lock.exists():
        owner = read_owner(lock)
        if owner and owner['token'] == config['token']:
            return
        if (not owner or process_status(owner.get('controller')) != 'dead'
                or not inactive_markers(lock)):
            raise RuntimeError(f'deployment lock is held: {lock}; owner alive or unknown '
                               '(legacy locks require manual inspection)')
        archived = lock.with_name(lock.name + '.stale-' + uuid.uuid4().hex)
        lock.rename(archived)
        print(f'[deploy] reclaimed inactive lock {lock}; retained metadata={archived}', flush=True)
    pending = lock.with_name(lock.name + '.pending-' + uuid.uuid4().hex)
    pending.mkdir()
    try:
        save(pending / 'owner', {'version': 2, 'token': config['token'],
                                'controller': controller, 'run': config['run']})
        pending.rename(lock)  # Publish a complete owner record, even if killed during creation.
    finally:
        if pending.exists():
            shutil.rmtree(pending)


def acquire(config):
    for lock in roots(config):
        with lock_guard(lock):
            acquire_one(config, lock)


def release(config):
    for lock in roots(config):
        with lock_guard(lock):
            owner = read_owner(lock)
            if not owner or owner['token'] != config['token']:
                continue
            if not inactive_markers(lock):
                raise RuntimeError(f'active or interrupted deployment at {lock}; owner alive or unknown')
            for active in lock.glob('active-*'):
                active.unlink()
            (lock / 'owner').unlink()
            lock.rmdir()


def target_files(config, path_type):
    root = Path(config['repo'] if path_type == 'api' else config['hccl_root'])
    files = [root / 'bin' / name for name in config['binaries']]
    files += [Path(config['repo']) / 'scripts' / name for name in
              ('run_mpi_rank_isolated.sh', 'measurement_mode.py')]
    return files


def artifact_snapshot(config):
    vendor = Path(config['vendor'])
    if not vendor.is_dir() or vendor.is_symlink():
        raise RuntimeError(f'expected a real vendor directory: {vendor}')
    marker = vendor / 'hccl_api_test_package.info'
    values = dict(line.split('=', 1) for line in marker.read_text().splitlines() if '=' in line)
    expected = {'package': 'hccl_api_test', 'mode': 'aicpu_ts',
                'measurement_mode': config['measurement_mode'],
                'algorithm': config['algorithm'], 'operator': config['operator']}
    if any(values.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f'installed package marker mismatch: {values}, expected {expected}')
    if values.get('kernel_iterations', '1') != '1':
        raise RuntimeError('multi-iteration diagnostic packages cannot be benchmarked')
    paths = [p for p in vendor.rglob('*') if p.is_file()]
    if not any(p.name == 'libcust_opapi.so' for p in paths):
        raise RuntimeError('installed package has no libcust_opapi.so')
    # Check installed files against the primary node, not just the marker.
    return {str(p.relative_to(vendor)): digest(p) for p in paths}


def agent(request):
    config = request['config']
    if request['action'] not in ('install', 'backup'):
        return agent_operation(request)
    markers = []
    identity = process_identity(os.getpid(), config.get('agent_endpoint', ''))
    try:
        for lock in roots(config):
            with lock_guard(lock):
                acquire_one(config, lock)
                active = lock / ('active-' + uuid.uuid4().hex)
                save(active, identity)
                markers.append((lock, active))
        return agent_operation(request)
    finally:
        for lock, active in markers:
            with lock_guard(lock):
                active.unlink(missing_ok=True)


def agent_operation(request):
    config, action = request['config'], request['action']
    stage = Path(config['run']) / 'deploy' / 'staging'
    if action == 'probe':
        for tool in ('rsync', 'ldd'):
            if not shutil.which(tool):
                raise RuntimeError(f'missing {tool}')
        result = {}
        for path in [Path(config['repo']), Path(config['run']).parent]:
            if not path.is_dir() or not os.access(path, os.W_OK):
                raise RuntimeError(f'not a writable directory: {path}')
        result['free_bytes'] = shutil.disk_usage(Path(config['run']).parent).free
        if result['free_bytes'] < 1024 ** 3:
            raise RuntimeError('less than 1 GiB free for deployment')
        return result
    if action == 'release':
        release(config)
        return {'released': True}
    if action == 'lock':
        acquire(config)
        stage.mkdir(parents=True, exist_ok=True)
        return {'locked': True}
    if action == 'backup':
        acquire(config)
        # Put backup ownership markers on the actual destination filesystem.
        # A second host seeing this token has the same shared destination.
        targets = []
        for kind in ('hccl', 'api'):
            if config[kind]:
                targets += target_files(config, kind)
        if config['api']:
            targets.append(Path(config['vendor']))
        locations = []
        for target in sorted(set(targets)):
            if target.is_symlink():
                raise RuntimeError(f'refusing to replace symlink target: {target}')
            backup = target.parent / ('.' + target.name + '.benchmark-backup-' + config['token'])
            if backup.exists():
                if not (backup / 'complete').is_file():
                    raise RuntimeError(f'incomplete backup: {backup}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            backup.mkdir()
            if target.is_dir():
                needed = sum(p.stat().st_size for p in target.rglob('*') if p.is_file())
                if shutil.disk_usage(target.parent).free < needed * 2 + 1024 ** 3:
                    raise RuntimeError(f'insufficient backup/install space for {target}')
                shutil.copytree(target, backup / 'original', symlinks=True)
            elif target.exists():
                shutil.copy2(target, backup / 'original')
            (backup / 'complete').write_text(config['token'])
            locations.append(str(backup))
        return {'backups': locations}
    if action == 'check_staging_space':
        required = request.get('payload_bytes', 0)
        if shutil.disk_usage(stage).free < required + 1024 ** 3:
            raise RuntimeError('insufficient staging space for artifacts plus 1 GiB reserve')
        return {'space_available': True}
    if action in ('install', 'verify'):
        manifest = request['manifest']
        kind = manifest['path_type']
        if action == 'install':
            acquire(config)
            payload = stage / kind
            for item in manifest['files']:
                if digest(payload / item['payload']) != item['sha256']:
                    raise RuntimeError(f'transferred artifact checksum mismatch: {item["payload"]}')
            if kind == 'api':
                # Shared vendor directory: a completed receipt is written only
                # after successful install and full content verification.
                receipt = Path(config['vendor']).parent / ('.benchmark-installed-' + config['token'])
                if not receipt.exists():
                    installer = payload / 'custom.run'
                    installer.chmod(0o755)
                    print(command([str(installer),
                                   '--install-path=' + str(install_root(config))], timeout=1800), flush=True)
                    if artifact_snapshot(config) != manifest['vendor_files']:
                        raise RuntimeError('installed vendor files differ from primary node')
                    receipt.write_text(config['token'])
            for item in manifest['files']:
                if not item.get('target'):
                    continue
                target = Path(item['target'])
                if (target.is_file() and digest(target) == item['sha256']
                        and target.stat().st_mode & 0o777 == item['mode']):
                    continue
                if target.is_symlink():
                    raise RuntimeError(f'refusing symlink replacement: {target}')
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name('.' + target.name + '.' + config['token'])
                shutil.copy2(payload / item['payload'], temporary)
                temporary.chmod(item['mode'])
                temporary.replace(target)
        for item in manifest['files']:
            if item.get('target') and digest(item['target']) != item['sha256']:
                raise RuntimeError(f'deployed artifact differs: {item["target"]}')
        if kind == 'api' and artifact_snapshot(config) != manifest['vendor_files']:
            raise RuntimeError('installed vendor content mismatch')
        for binary in manifest['binaries']:
            if not os.access(binary, os.X_OK):
                raise RuntimeError(f'not executable: {binary}')
            dependencies(binary)
        return {'verified': kind}
    raise ValueError(f'unknown agent action {action}')


def invoke(config, index, action, log_name, **kwargs):
    host = config['hosts'][index]
    log = Path(config['run']) / 'deploy' / f'node_{index}' / log_name
    log.parent.mkdir(parents=True, exist_ok=True)
    agent_config = dict(config, agent_endpoint=config['user'] + '@' + host)
    request = {'config': agent_config, 'action': action, **kwargs}
    # Agent source and arguments are quoted independently; no user text is eval'd.
    source = Path(__file__).read_text()
    request['source'] = source
    env_script = f'''set -e
if [ -f {shlex.quote(config['cann'] + '/set_env.sh')} ]; then
    source {shlex.quote(config['cann'] + '/set_env.sh')} </dev/null
elif [ -f {shlex.quote(str(Path(config['cann']).parent / 'set_env.sh'))} ]; then
    source {shlex.quote(str(Path(config['cann']).parent / 'set_env.sh'))} </dev/null
else
    echo 'CANN set_env.sh not found' >&2; exit 2
fi
export ASCEND_HOME_PATH={shlex.quote(config['cann'])}
export ASCEND_OPP_PATH={shlex.quote(config['cann'] + '/opp')}
export ASCEND_CUSTOM_OPP_PATH={shlex.quote(config['vendor'])}
export MPI_PATH={shlex.quote(config['mpi'])}
export PATH={shlex.quote(config['mpi'] + '/bin')}:"$PATH"
export LD_LIBRARY_PATH={shlex.quote(config['mpi'] + '/lib')}:"${{LD_LIBRARY_PATH:-}}"
exec python3 -c {shlex.quote(source)} --agent
'''
    args = ['bash', '-c', env_script] if index == 0 else [
        'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        config['user'] + '@' + host, 'bash -c ' + shlex.quote(env_script)]
    print(f'[deploy] node={host} starting {action}; log={log}', flush=True)
    with log.open('a') as out:
        try:
            result = subprocess.run(args, input=json.dumps(request), stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=2100)
        except (OSError, subprocess.TimeoutExpired) as exc:
            out.write(f'{action} transport error: {exc}\n')
            out.flush()
            raise RuntimeError(f'{host} {action} transport failed; remote state must be checked: {log}') from exc
        out.write(result.stdout)
    print(f'[deploy] node={host} action={action} exit={result.returncode} log={log}', flush=True)
    if result.returncode:
        raise RuntimeError(f'{host} {action} failed; see {log}: {result.stdout[-2000:]}')
    line = next((s for s in reversed(result.stdout.splitlines()) if s.startswith('DEPLOY_RESULT=')), None)
    if line is None:
        raise RuntimeError(f'{host}: missing deployment result')
    data = json.loads(line.partition('=')[2])
    for backup in data.get('backups', ()):
        print(f'[deploy] node={host} retained backup={backup}', flush=True)
    return data


def install_root(config):
    vendor = Path(config['vendor'])
    if not vendor.is_absolute() or vendor.parts[-2:] != ('vendors', 'customize'):
        raise RuntimeError('custom-op vendor must end with /vendors/customize: ' + str(vendor))
    return vendor.parent.parent


def prepare(config):
    if config['api']:
        install_root(config)
    # Environment consistency is the developer's responsibility.
    for index in range(len(config['hosts'])):
        invoke(config, index, 'probe', 'preflight.log')


def prepare_path(config, kind):
    config = dict(config, api=kind == 'api', hccl=kind == 'hccl')
    for index in range(len(config['hosts'])):
        invoke(config, index, 'lock', 'preflight.log')
    for index in range(len(config['hosts'])):
        invoke(config, index, 'backup', 'preflight.log')


def deploy(config, kind):
    config = dict(config, api=kind == 'api', hccl=kind == 'hccl')
    payload = Path(config['run']) / 'deploy' / 'payload' / kind
    payload.mkdir(parents=True, exist_ok=True)
    manifest = {'path_type': kind, 'algorithm': config['algorithm'],
                'measurement_mode': config['measurement_mode'], 'files': [], 'binaries': []}
    for i, target in enumerate(target_files(config, kind)):
        if not target.is_file():
            raise RuntimeError(f'missing built artifact {target}')
        name = str(i)
        shutil.copy2(target, payload / name)
        manifest['files'].append({'payload': name, 'target': str(target),
                                  'sha256': digest(target), 'mode': target.stat().st_mode & 0o777})
        if target.parent.name == 'bin':
            manifest['binaries'].append(str(target))
    if kind == 'api':
        packages = list((Path(config['repo']) / 'custom_op_aicpu/build_out').glob('custom_opp_*.run'))
        if len(packages) != 1:
            raise RuntimeError('expected exactly one freshly built custom-op installer')
        shutil.copy2(packages[0], payload / 'custom.run')
        manifest['files'].append({'payload': 'custom.run', 'sha256': digest(packages[0])})
        manifest['vendor_files'] = artifact_snapshot(config)
        # Primary installation already completed; shared vendor nodes can skip it.
        (Path(config['vendor']).parent / ('.benchmark-installed-' + config['token'])).write_text(config['token'])
    manifest_path = Path(config['run']) / 'deploy/manifest.json'
    all_manifests = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    all_manifests[kind] = manifest
    manifest['nodes'] = {host: 'pending' for host in config['hosts']}
    save(manifest_path, all_manifests)
    payload_bytes = sum(p.stat().st_size for p in payload.iterdir() if p.is_file())
    for index in range(1, len(config['hosts'])):
        try:
            invoke(config, index, 'check_staging_space', 'verify.log',
                   payload_bytes=payload_bytes)
        except Exception as exc:
            manifest['nodes'][config['hosts'][index]] = 'failed: ' + str(exc)
            save(manifest_path, all_manifests)
            raise
    local_logs = Path(config['run']) / 'deploy/node_0'
    local_logs.mkdir(parents=True, exist_ok=True)
    (local_logs / 'transfer.log').write_text('Primary-node artifacts built locally; no transfer.\n')
    with (local_logs / 'install.log').open('a') as stream:
        stream.write(f'{kind}: primary build/install logs are in {config["run"]}/build/\n')
    for index, host in enumerate(config['hosts']):
        try:
            if index:
                remote_stage = Path(config['run']) / 'deploy/staging' / kind
                args = ['rsync', '-a', '--partial', '--protect-args', '-e',
                        'ssh -o BatchMode=yes -o ConnectTimeout=10', str(payload) + '/',
                        f'{config["user"]}@{host}:{remote_stage}/']
                log = Path(config['run']) / 'deploy' / f'node_{index}' / 'transfer.log'
                log.parent.mkdir(parents=True, exist_ok=True)
                try:
                    transfer(args, log)
                except Exception as exc:
                    with log.open('a') as stream:
                        stream.write(str(exc) + '\n')
                    raise
                invoke(config, index, 'install', 'install.log', manifest=manifest)
            invoke(config, index, 'verify', 'verify.log', manifest=manifest)
            manifest['nodes'][host] = 'verified'
        except Exception as exc:
            manifest['nodes'][host] = 'failed: ' + str(exc)
            raise
        finally:
            save(manifest_path, all_manifests)


def main():
    if sys.argv[1:] == ['--process-status']:
        print('PROCESS_STATUS=' + local_process_status(json.load(sys.stdin)))
        return
    if len(sys.argv) == 2 and sys.argv[1] == '--agent':
        # Large vendor manifests travel over stdin, not the bounded argv space.
        request = json.load(sys.stdin)
        globals()['AGENT_SOURCE'] = request.get('source')
        print('DEPLOY_RESULT=' + json.dumps(agent(request)))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'prepare-path', 'deploy', 'release'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--repo')
    parser.add_argument('--cann')
    parser.add_argument('--mpi')
    parser.add_argument('--vendor')
    parser.add_argument('--hccl-root')
    parser.add_argument('--hosts')
    parser.add_argument('--user', default='root')
    parser.add_argument('--binaries')
    parser.add_argument('--api', action='store_true')
    parser.add_argument('--hccl', action='store_true')
    parser.add_argument('--algorithm', default='auto')
    parser.add_argument('--operator', default='none')
    parser.add_argument('--measurement-mode', default='normal')
    parser.add_argument('--path', choices=('hccl', 'api'))
    args = parser.parse_args()
    if args.action in ('prepare-path', 'deploy') and args.path is None:
        parser.error('--path is required for prepare-path/deploy')
    state = Path(args.run) / 'deploy/state.json'
    if args.action == 'prepare':
        config = vars(args).copy()
        config['hosts'] = args.hosts.split(',')
        config['binaries'] = args.binaries.split(',')
        config['token'] = uuid.uuid4().hex
        config['controller'] = process_identity(os.getppid(), args.user + '@' + config['hosts'][0])
        save(state, config)
        prepare(config)
    else:
        if not state.exists():
            return
        config = json.loads(state.read_text())
        if args.action == 'prepare-path':
            prepare_path(config, args.path)
        elif args.action == 'deploy':
            deploy(config, args.path)
        else:
            errors = []
            for index in range(len(config['hosts'])):
                try:
                    invoke(config, index, 'release', 'preflight.log')
                except Exception as exc:
                    errors.append(str(exc))
            if errors:
                raise RuntimeError('; '.join(errors))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'[deploy] ERROR: {error}', file=sys.stderr)
        sys.exit(1)
