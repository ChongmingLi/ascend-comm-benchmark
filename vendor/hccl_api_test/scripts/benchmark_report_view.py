"""Compact, progressively enhanced result groups for the offline run report."""
import html
from collections import OrderedDict
from typing import Callable

from benchmark_report_help import metric_help, row_guidance
from benchmark_report_status import describe_row


RESULTS_STYLE = r"""
.results-tools{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:18px 0}
.results-tools input{flex:1;max-width:420px}.results-tools label{font-size:13px}
.results-count{flex-basis:100%;margin:0}.result-group,.data-point{max-width:none}
.result-group{background:#fff;border:1px solid #dfe5ed;border-radius:10px;margin:12px 0}
.result-group>summary{list-style:none;display:flex;flex-wrap:wrap;align-items:center;gap:10px 20px;padding:16px}
.result-group>summary::-webkit-details-marker,.point-summary::-webkit-details-marker{display:none}
.result-group>summary:before{content:'▸';font-size:18px}.result-group[open]>summary:before{content:'▾'}
.group-scenario{font-weight:650;color:#172334}.group-range{color:#43536b}.group-counts{margin-left:auto;font-size:13px;color:#52647a}
.group-body{border-top:1px solid #e6ebf1;padding:0 14px 12px;overflow-x:auto}
.point-columns,.point-summary{display:grid;grid-template-columns:minmax(110px,1fr) minmax(125px,1fr) minmax(95px,.8fr) minmax(105px,.8fr) minmax(150px,1.6fr) 75px;align-items:center;gap:12px;min-width:800px}
.point-columns{font-size:12px;color:#66758a;padding:12px 10px;background:#f5f7fb}
.data-point{margin:0;border-bottom:1px solid #e6ebf1}.point-summary{list-style:none;padding:11px 10px;font-size:13px;color:#172334}
.point-summary:hover{background:#f8faff}.point-size,.point-algorithm{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.point-action{color:#24548e}.point-action:before{content:'▸ '}.data-point[open]>.point-summary .point-action:before{content:'▾ '}
.point-details{padding:4px 12px 16px;background:#fafbfd;min-width:760px;overflow-wrap:anywhere}
.point-details details{max-width:none}.point-details p{margin:10px 0}.point-details .row-guidance{max-width:none}
.metric-values,.retry-values{display:grid;grid-template-columns:minmax(180px,auto) 1fr;gap:7px 18px;font-size:13px;margin:12px 0}
.metric-values dt,.retry-values dt{color:#52647a}.metric-values dd,.retry-values dd{margin:0;overflow-wrap:anywhere}
.evidence-links{display:flex;flex-wrap:wrap;gap:8px 18px}.retry-attempt{border-top:1px solid #e6ebf1;padding:10px 0}
.group-pager{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding-top:12px;font-size:13px}
.group-pager button:disabled{opacity:.45;cursor:default}#results [hidden]{display:none!important}
.point-outcome,.algorithm-confirmation{display:block;color:#66758a;font-size:11px;margin-top:5px;white-space:normal}
.point-algorithm{white-space:normal}.point-algorithm-name{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
@media(max-width:700px){.group-counts{margin-left:0;flex-basis:100%;padding-left:24px}.results-tools input{min-width:180px}.group-body{padding:0 8px 10px}}
"""


def _escape(value):
    return html.escape(str(value), quote=True)


def _size(value):
    """Keep exact byte counts searchable while shortening the visible size."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return str(value)
    for scale, unit in ((1024 ** 3, "GiB"), (1024 ** 2, "MiB"), (1024, "KiB")):
        if number >= scale:
            return f"{number / scale:g} {unit}"
    return f"{number} B"


def _metric(value):
    return "—" if value is None or (isinstance(value, str) and value.strip().upper() in ("", "NA", "N/A", "NAN")) else value


def _point(row, config, link, status_labels, stage_labels):
    esc = _escape
    prefix, metrics = row["path_type"], row["metrics"]
    size = _size(row["bytes"])
    exact = str(row["bytes"]) + " B"
    historical = row.get("observation_scope") == "case_range"
    if historical:
        size += " – " + _size(row["max_bytes"]) + "（历史批次）"
        exact += " – " + str(row["max_bytes"]) + " B（历史批次）"
    valid = row["performance_valid"]
    state = describe_row(row)
    invalid = "性能证据不完整，原始观测仅在详情中保留，不可用于性能比较。"
    time_key, bandwidth_key = prefix + "通信耗时(us)", prefix + "通信带宽(GB/s)"
    time = _metric(metrics.get(time_key)) if valid else "—"
    bandwidth = _metric(metrics.get(bandwidth_key)) if valid else "—"
    algorithm = row["actual_algorithm"] or "未采集/无法确认"
    summary = '<summary class="point-summary"><span class="point-size" title="' + esc(exact) + '">' + esc(size) + '</span>'
    summary += '<span><span class="badge ' + esc(row["status"]) + '">' + esc(state["label"] or status_labels.get(row["status"], row["status"])) + '</span><small class="point-outcome">执行：' + esc(state["execution"]) + ' · 性能：' + esc(state["performance"]) + '</small></span>'
    for cls, value, key in (("point-time", time, time_key), ("point-bandwidth", bandwidth, bandwidth_key)):
        summary += '<span class="' + cls + '" title="' + esc(metric_help(key, config) if valid else invalid) + '">' + esc(value) + '</span>'
    summary += '<span class="point-algorithm" title="' + esc(algorithm) + '"><span class="point-algorithm-name">' + esc(algorithm) + '</span><small class="algorithm-confirmation">' + esc(state["algorithm"]) + '</small></span><span class="point-action">详情</span></summary>'
    detail = '<div class="point-details"><p><b>数据量：</b>' + esc(exact) + ' · <b>阶段：</b>' + esc(stage_labels.get(row["stage"], row["stage"])) + ' · <b>性能可用：</b>' + ("是" if valid else "否") + '</p>'
    detail += '<p><b>执行状态：</b>' + esc(state["execution"]) + ' · <b>性能：</b>' + esc(state["performance"]) + ' · <b>算法确认：</b>' + esc(state["algorithm"]) + '</p>'
    if historical:
        detail += '<p class="muted">历史批次记录覆盖一个数据量范围，不能作为逐点结果。</p>'
    if not valid:
        detail += '<p class="notice">' + esc(invalid) + '</p>'
    detail += '<p>' + esc((state["explanation"] if row.get("stage") == "algorithm" else row["reason"]) or ("执行与所采用批次的解析审计通过" if valid else "当前证据尚不足以确认性能结果。")) + '</p>'
    detail += '<p class="muted row-guidance">怎么用：' + esc(row_guidance(row, config)) + '</p>'
    detail += '<p><b>请求算法：</b>' + esc(row["requested_algorithm"] or "自动选择") + '<br><b>实际观测算法：</b>' + esc(algorithm) + '<br><b>算法验收：</b>' + esc(state["algorithm"]) + '（' + esc(row["algorithm_status"]) + '）</p>'
    if row["algorithm_reason"]:
        detail += '<details><summary>原始算法验收说明</summary>' + esc(row["algorithm_reason"]) + '</details>'
    if metrics:
        if row.get("probe_warning"):
            detail += '<p class="notice">' + esc(row["probe_warning"]) + '</p>'
        if row.get("probe_quality", {}).get("accepted") is False:
            from benchmark_ccu_probe_retry import PROBE_FIELDS
            metrics = {key: "" if key in PROBE_FIELDS else value for key, value in metrics.items()}
        detail += '<details><summary>全部指标（原表观测值）</summary><dl class="metric-values">' + ''.join('<dt><abbr title="' + esc(metric_help(key, config)) + '">' + esc(key) + '</abbr></dt><dd>' + esc("—" if value is None or value == "" else value) + '</dd>' for key, value in metrics.items()) + '</dl></details>'
    detail += '<p><b>日志与证据</b></p><div class="evidence-links">' + ''.join(link(item) for item in row["logs"]) + '</div>'
    if row["retries"]:
        detail += '<details><summary>重跑记录（' + esc(len(row["retries"])) + ' 次）</summary>'
        for item in row["retries"]:
            detail += '<div class="retry-attempt"><b>第' + esc(item.get("尝试次数", "?")) + '次：' + esc(item.get("状态", "?")) + '</b><dl class="retry-values">' + ''.join('<dt>' + esc(key) + '</dt><dd>' + esc(value) + '</dd>' for key, value in item.items()) + '</dl></div>'
        detail += '</details>'
    if row["rerun_command"]:
        detail += '<details><summary>重跑此数据点</summary><p class="muted">在原远程测试环境执行此命令，启动新的单点测试。</p><pre><code>' + esc(row["rerun_command"]) + '</code></pre><button type="button" class="copy">复制命令</button></details>'
    return '<details class="data-point" data-status="' + esc(row["status"]) + '" data-performance-valid="' + esc(str(bool(valid)).lower()) + '" data-size="' + esc(exact) + '">' + summary + detail + '</div></details>'


def render_results(report: dict, *, link: Callable, status_labels: dict, stage_labels: dict) -> str:
    """Render grouped point details; pagination is enabled only after JS loads."""
    esc, groups = _escape, OrderedDict()
    for row in report["rows"]:
        key = tuple(row.get(field) for field in ("path_type", "operator", "dtype", "ranks"))
        groups.setdefault(key, []).append(row)
    body = '<div class="results-tools"><input id="search" type="search" aria-label="搜索测试点" placeholder="搜索算子、数据量、算法或原因"><select id="status" aria-label="筛选测试状态"><option value="">全部状态</option><option value="attention">仅需关注</option>'
    body += ''.join('<option value="' + esc(state) + '">' + esc(label) + '</option>' for state, label in status_labels.items())
    body += '</select><label>每组每页 <select id="page-size"><option value="10">10 点</option><option value="20">20 点</option><option value="50">50 点</option><option value="all">全部</option></select></label><button type="button" id="expand-groups">展开匹配分组</button><button type="button" id="collapse-groups">收起分组</button><p id="visible" class="muted results-count">共 ' + esc(len(report["rows"])) + ' 条记录，' + esc(len(groups)) + ' 个分组；展开分组查看数据点。</p></div><div id="results">'
    for index, (key, rows) in enumerate(groups.items()):
        path_type, operator, dtype, ranks = key
        scenario = f"{path_type} · {operator} · {dtype} · {ranks if ranks else '未知'} Rank"
        lower = min(row["bytes"] for row in rows)
        upper = max(row.get("max_bytes", row["bytes"]) if row.get("observation_scope") == "case_range" else row["bytes"] for row in rows)
        size_range = _size(lower) + (" – " + _size(upper) if upper != lower else "")
        counts = f"{len(rows)} 点 · 性能可用 {sum(bool(row['performance_valid']) for row in rows)} · 需关注 {sum(row['status'] != 'PASS' for row in rows)}"
        body += '<details class="result-group" id="result-group-' + esc(index) + '" data-scenario="' + esc(scenario) + '" data-total="' + esc(len(rows)) + '"><summary class="group-summary"><span class="group-scenario">' + esc(scenario) + '</span><span class="group-range">' + esc(size_range) + '</span><span class="group-counts">' + esc(counts) + '</span></summary><div class="group-body">'
        body += '<div class="point-columns" aria-hidden="true"><span>数据量</span><span>状态 / 执行 / 性能</span><span>通信耗时 μs</span><span>带宽 GB/s</span><span>实际算法 / 确认状态</span><span>展开查看</span></div>'
        body += ''.join(_point(row, report["run"]["config"], link, status_labels, stage_labels) for row in rows)
        body += '<div class="group-pager" hidden><button type="button" class="previous-page">上一页</button><span class="page-count"></span><button type="button" class="next-page">下一页</button></div></div></details>'
    if not groups:
        body += '<p class="notice">尚无可列出的测试点。请查看运行日志及下方诊断。</p>'
    return body + '</div>' + _SCRIPT


_SCRIPT = r"""<script>
(()=>{
const root=document.getElementById('results'),search=document.getElementById('search'),status=document.getElementById('status'),size=document.getElementById('page-size');
const groups=Array.from(root.querySelectorAll('.result-group')).map(el=>({el,page:0,points:Array.from(el.querySelectorAll('.data-point'))}));
let filtering=false,savedOpen=new Map(),autoOpen=null;
groups.forEach(g=>{g.points.forEach(p=>p.searchText=(g.el.dataset.scenario+' '+p.dataset.size+' '+p.textContent).toLowerCase());g.matches=g.points;
g.el.querySelector('.group-pager').hidden=false;
g.el.querySelector('.previous-page').addEventListener('click',()=>{g.page--;draw(g);count()});
g.el.querySelector('.next-page').addEventListener('click',()=>{g.page++;draw(g);count()});
g.el.querySelector('.group-summary').addEventListener('click',()=>{if(autoOpen&&autoOpen.group===g)autoOpen=null});});
function draw(g){const limit=size.value==='all'?Math.max(g.matches.length,1):Number(size.value),pages=Math.max(1,Math.ceil(g.matches.length/limit));
g.page=Math.max(0,Math.min(g.page,pages-1));const current=new Set(g.matches.slice(g.page*limit,(g.page+1)*limit));g.shown=current.size;
g.points.forEach(p=>p.hidden=!current.has(p));g.el.hidden=!g.matches.length;
const valid=g.matches.filter(p=>p.dataset.performanceValid==='true').length,attention=g.matches.filter(p=>p.dataset.status!=='PASS').length;
g.el.querySelector('.group-counts').textContent=(g.matches.length===g.points.length?g.points.length+' 点':'匹配 '+g.matches.length+' / 全组 '+g.points.length+' 点')+' · 性能可用 '+valid+' · 需关注 '+attention;
g.el.querySelector('.previous-page').disabled=g.page===0;g.el.querySelector('.next-page').disabled=g.page>=pages-1;
g.el.querySelector('.page-count').textContent='匹配 '+g.matches.length+' / 总计 '+g.points.length+' 点 · 第 '+(g.page+1)+' / '+pages+' 页，本页 '+current.size+' 点';}
function count(){const matched=groups.reduce((n,g)=>n+g.matches.length,0),shown=groups.reduce((n,g)=>n+g.shown,0),total=groups.reduce((n,g)=>n+g.points.length,0),live=groups.filter(g=>g.matches.length).length;
document.getElementById('visible').textContent='匹配 '+matched+' / 总计 '+total+' 点 · 各组当前页合计 '+shown+' 点（展开分组后可见） · '+live+' 个匹配分组';}
function filter(){const q=search.value.trim().toLowerCase(),s=status.value,active=Boolean(q||s);
if(active&&!filtering)savedOpen=new Map(groups.map(g=>[g,g.el.open]));
if(autoOpen){autoOpen.group.el.open=autoOpen.wasOpen;autoOpen=null;}
if(!active&&filtering)groups.forEach(g=>g.el.open=savedOpen.get(g));
groups.forEach(g=>{g.page=0;g.matches=g.points.filter(p=>p.searchText.includes(q)&&(!s||(s==='attention'?p.dataset.status!=='PASS':p.dataset.status===s)));draw(g)});
const live=groups.filter(g=>g.matches.length);if(active&&live.length===1){autoOpen={group:live[0],wasOpen:live[0].el.open};live[0].el.open=true;}
filtering=active;count();}
search.addEventListener('input',filter);status.addEventListener('change',filter);size.addEventListener('change',()=>{groups.forEach(g=>{g.page=0;draw(g)});count()});
document.getElementById('expand-groups').addEventListener('click',()=>{autoOpen=null;groups.filter(g=>!g.el.hidden).forEach(g=>g.el.open=true)});
document.getElementById('collapse-groups').addEventListener('click',()=>{autoOpen=null;groups.filter(g=>!g.el.hidden).forEach(g=>g.el.open=false)});
root.querySelectorAll('.copy').forEach(button=>button.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(button.parentElement.querySelector('code').textContent);button.textContent='已复制'}catch(error){button.textContent='请选中上方命令复制'}}));
filter();
})();
</script>"""
