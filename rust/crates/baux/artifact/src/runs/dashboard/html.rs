use crate::artifact::json::{self, Value};
use crate::artifact::runs::{Record, field};

pub(super) struct RunView {
    pub(super) idx: usize,
    pub(super) label: String,
    pub(super) color: &'static str,
    pub(super) ctx: &'static str,
    pub(super) cohort: &'static str,
    pub(super) optimizer: String,
    pub(super) summary_only: bool,
    pub(super) first_nll: Option<f64>,
    pub(super) last_nll: Option<f64>,
    pub(super) delta_nll: Option<f64>,
    pub(super) wall_ms: Option<f64>,
}

pub(super) fn append_sidebar(html: &mut String, views: &[RunView]) {
    html.push_str("<div class=\"wb-shell\">\n<aside class=\"wb-sidebar\">\n");
    html.push_str("<div class=\"wb-brand\"><h1>baux Runs</h1></div>\n");
    html.push_str("<div class=\"wb-controls\">\n");

    html.push_str("<div class=\"wb-ctrl-row\">\n");
    html.push_str(
        "<div><div class=\"wb-btn-row\"><button class=\"wb-btn active\" id=\"btn-theme-paper\" \
         onclick=\"wbSetTheme('paper')\">Paper</button><button class=\"wb-btn\" \
         id=\"btn-theme-dark\" onclick=\"wbSetTheme('dark')\">Dark</button></div></div>\n",
    );
    html.push_str(
        "<div><div class=\"wb-btn-row\"><button class=\"wb-btn active\" id=\"btn-x-log\" \
         onclick=\"wbSetXScale('log')\">Log</button><button class=\"wb-btn\" id=\"btn-x-lin\" \
         onclick=\"wbSetXScale('value')\">Lin</button></div></div>\n",
    );
    html.push_str(
        "<div><div class=\"wb-btn-row\"><button class=\"wb-btn active\" id=\"btn-cand\" \
         onclick=\"wbToggleProposals()\">Cloud</button></div></div>\n",
    );
    html.push_str("</div>\n");

    html.push_str("<div class=\"wb-btn-row\">\n");
    html.push_str(
        "<button class=\"wb-btn active\" id=\"btn-f-bo\" onclick=\"wbFilter('bo', \
         this)\">BO</button>\n",
    );
    html.push_str(
        "<button class=\"wb-btn\" id=\"btn-f-1m\" onclick=\"wbFilter('1M', this)\">1M</button>\n",
    );
    html.push_str("<button class=\"wb-btn\" onclick=\"wbFilter('577K', this)\">577K</button>\n");
    html.push_str("<button class=\"wb-btn\" onclick=\"wbFilter('64K', this)\">64K</button>\n");
    html.push_str("<button class=\"wb-btn\" onclick=\"wbFilter('all', this)\">All</button>\n");
    html.push_str("</div>\n");

    html.push_str(
        "<div><div class=\"wb-ctrl-label\">Smooth: <span \
         id=\"wb-smooth-val\">0.00</span></div><input type=\"range\" id=\"wb-smooth\" min=\"0\" \
         max=\"0.95\" step=\"0.05\" value=\"0\" oninput=\"wbSetSmooth(this.value)\" \
         style=\"width:100%\"></div>\n",
    );
    html.push_str("</div>\n");

    html.push_str("<div class=\"wb-run-list\">\n");
    for (i, v) in views.iter().enumerate() {
        if v.summary_only {
            continue;
        }
        sidebar_item(html, i, v);
    }
    if views.iter().any(|v| v.summary_only) {
        html.push_str("<div class=\"wb-sec-hdr\" style=\"margin-top:6px\">Summary</div>\n");
        for (i, v) in views.iter().enumerate() {
            if !v.summary_only {
                continue;
            }
            sidebar_item(html, i, v);
        }
    }
    html.push_str("</div></aside>\n");
}

fn sidebar_item(html: &mut String, i: usize, v: &RunView) {
    let nll_str = match (v.first_nll, v.last_nll) {
        (Some(f), Some(l)) => format!("{f:.3}&rarr;<b>{l:.3}</b>"),
        _ => "n/a".into(),
    };
    let delta_str = match v.delta_nll {
        Some(d) if d < 0.0 => format!("<span class=\"wb-good\">{d:+.4}</span>"),
        Some(d) => format!("<span class=\"wb-bad\">{d:+.4}</span>"),
        None => String::new(),
    };
    let ms_str = v.wall_ms.map(|w| format!("{w:.0}ms")).unwrap_or_default();
    html.push_str(&format!(
        "<div class=\"wb-run-item\" onmouseenter=\"wbHighlight({i}, true)\" \
         onmouseleave=\"wbHighlight({i}, false)\"><label class=\"wb-run-check\"><input \
         type=\"checkbox\" checked data-idx=\"{i}\" onchange=\"wbToggleRun({i}, \
         this.checked)\"><span class=\"wb-swatch\" style=\"background:{}\"></span></label><div \
         class=\"wb-run-info\"><div class=\"wb-run-title\"><span class=\"wb-run-name\">{}</span> \
         <a href=\"#run-diff-{}\" onclick=\"wbOpenDiff({})\" \
         class=\"wb-diff-link\">diff</a></div><div \
         class=\"wb-run-metrics\"><span>{nll_str}</span> {delta_str} \
         <span>{ms_str}</span></div></div></div>\n",
        escape(v.color),
        escape(&v.label),
        v.idx,
        v.idx,
    ));
}

pub(super) fn append_echarts(
    html: &mut String,
    views: &[RunView],
    chart_configs: &[(&str, &str, String)],
) {
    let meta: Vec<Value> = views
        .iter()
        .map(|v| {
            json::json!({
                "label": v.label,
                "ctx": v.ctx,
                "cohort": v.cohort,
                "optimizer": v.optimizer,
                "color": v.color,
                "summary_only": v.summary_only,
                "last_nll": v.last_nll.unwrap_or(12.5),
            })
        })
        .collect();
    let meta_json = json::to_string(&json::json!(meta))
        .unwrap_or_else(|_| "[]".into())
        .replace('<', "\\u003c");
    html.push_str(&format!(
        "<script src=\"https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js\"></script>\n\
        <script>\n\
        const WB_RUNS = {meta_json};\n\
        let WB_RAW_CHARTS = {{}};\n\
        const WB_INSTANCES = {{}};\n"
    ));
    for (metric, _, cfg) in chart_configs {
        html.push_str(&format!(
            "WB_RAW_CHARTS[{metric:?}] = {};\n",
            cfg.replace('<', "\\u003c")
        ));
    }
    html.push('\n');
    html.push_str(DASHBOARD_JS);
    html.push_str("</script>\n");
}

fn append_traces(html: &mut String, seq: &[Value]) {
    if seq.is_empty() {
        return;
    }
    html.push_str("<div class=\"traces\">");
    for item in seq {
        let y = field(item, "y");
        let pts = item["points"].as_u64().unwrap_or(0);
        let f = item["first"]
            .as_seq()
            .and_then(|a| a.get(1))
            .and_then(|v| v.as_f64());
        let l = item["last"]
            .as_seq()
            .and_then(|a| a.get(1))
            .and_then(|v| v.as_f64());
        if let (Some(f), Some(l)) = (f, l) {
            html.push_str(&format!(
                "<span class=\"trace-pill\"><b>{}</b>: {:.6} &rarr; {:.6} ({} pts)</span>",
                escape(y),
                f,
                l,
                pts
            ));
        }
    }
    html.push_str("</div>");
}

fn append_patch(html: &mut String, patch: &str) {
    if patch.is_empty() {
        return;
    }
    html.push_str("<pre class=\"diff\">");
    for line in patch.lines() {
        let cls = if line.starts_with("+++") || line.starts_with("---") || line.starts_with("diff ")
        {
            "diff-hdr"
        } else if line.starts_with('+') {
            "diff-add"
        } else if line.starts_with('-') {
            "diff-del"
        } else if line.starts_with("@@") {
            "diff-hunk"
        } else {
            ""
        };
        if cls.is_empty() {
            html.push_str(&escape(line));
        } else {
            html.push_str(&format!("<span class=\"{cls}\">{}</span>", escape(line)));
        }
        html.push('\n');
    }
    html.push_str("</pre>");
}

fn append_diff(html: &mut String, d: &Value) {
    let from = field(d, "compared_from_commit");
    let files: Vec<&str> = d["optimizer_files_changed"]
        .as_seq()
        .map(|s| s.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    let patch = field(d, "optimizer_patch");
    if files.is_empty() && patch.is_empty() {
        return;
    }
    html.push_str(&format!(
        "<details><summary>JJ Optimizer Code Diff from <code>{}</code> ({} files \
         changed)</summary>",
        escape(from.get(..8).unwrap_or(from)),
        files.len()
    ));
    if !files.is_empty() {
        html.push_str(&format!(
            "<div class=\"file-list\">{}</div>",
            escape(&files.join(", "))
        ));
    }
    append_patch(html, patch);
    html.push_str("</details>");
}

pub(super) fn append_card(html: &mut String, v: &RunView, r: &Record, diff: Option<&Value>) {
    let short_commit = r.commit.get(..12).unwrap_or(&r.commit);
    let short_change = r.change.get(..12).unwrap_or(&r.change);
    html.push_str(&format!(
        "<div class=\"run-card\" id=\"run-diff-{}\"><div class=\"run-head\"><span \
         class=\"wb-swatch\" style=\"background:{}\"></span><strong>{}</strong> <span \
         class=\"badge\">{}</span> <span class=\"mono\">commit {} ({})</span></div>",
        v.idx,
        v.color,
        escape(&v.label),
        escape(v.cohort),
        escape(short_commit),
        escape(short_change),
    ));
    html.push_str(&format!(
        "<div class=\"run-meta\">artifacts: <code>{}</code></div>",
        escape(&r.output)
    ));
    if let Some(seq) = r.measurements.as_seq() {
        append_traces(html, seq);
    }
    if let Some(d) = diff {
        append_diff(html, d);
    }
    html.push_str("</div>\n");
}

pub(super) fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

const DASHBOARD_JS: &str = include_str!("dashboard.js");
pub(super) const HEADER: &str = include_str!("header.html");
