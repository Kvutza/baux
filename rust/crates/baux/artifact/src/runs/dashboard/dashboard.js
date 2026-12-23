const WB_VISIBLE = WB_RUNS.map(() => true);
let WB_SMOOTH = 0.0;
let WB_THEME = 'paper';
let WB_SHOW_PROPOSALS = true;

function wbStyleOptionForTheme(opt, theme, metric) {
  const isPaper = (theme === 'paper');
  const fg = isPaper ? '#0f172a' : '#e2e8f0';
  const sub = isPaper ? '#334155' : '#94a3b8';
  const gridLine = isPaper ? '#e2e8f0' : '#222738';
  const bg = isPaper ? '#ffffff' : 'transparent';
  opt.backgroundColor = bg;
  opt.textStyle = { fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif', color: fg };
  if (metric === 'summary_bar' && Array.isArray(opt.grid) && opt.grid[0]) {
    opt.grid[0].containLabel = true;
  }
  if (Array.isArray(opt.dataZoom)) {
    opt.dataZoom.forEach(dz => {
      if (dz.type === 'slider') {
        dz.height = 16;
        dz.bottom = 8;
        dz.showDetail = false;
      }
    });
  }
  const styleAxis = (ax, isY) => {
    if (!ax) return;
    ax.nameTextStyle = { color: fg, fontSize: 12, fontWeight: 600 };
    ax.axisLabel = { color: sub, fontSize: 11, margin: 8 };
    if (isY && ax.type === 'value') {
      ax.axisLabel.formatter = (v) => (typeof v === 'number' ? v.toFixed(3) : v);
    }
    ax.axisLine = { show: true, lineStyle: { color: gridLine } };
    ax.splitLine = { show: true, lineStyle: { color: gridLine, type: 'dashed' } };
  };
  styleAxis(opt.xAxis, false);
  styleAxis(opt.yAxis, true);
}

function wbInit() {
  if (typeof echarts === 'undefined') return;
  for (const [metric, rawOpt] of Object.entries(WB_RAW_CHARTS)) {
    if (!rawOpt._origSeries) {
      rawOpt._origSeries = rawOpt.series.map(s => ({
        name: s.name,
        type: s.type,
        step: s.step,
        data: Array.isArray(s.data) ? s.data.map(pt => Array.isArray(pt) ? [pt[0], pt[1]] : pt) : []
      }));
    }
    const el = document.getElementById('chart-' + metric);
    if (!el) continue;
    if (WB_INSTANCES[metric]) {
      WB_INSTANCES[metric].dispose();
    }
    wbStyleOptionForTheme(rawOpt, WB_THEME, metric);
    const chart = echarts.init(el, WB_THEME === 'dark' ? 'dark' : null, { renderer: 'svg' });
    chart.setOption(rawOpt);
    WB_INSTANCES[metric] = chart;
  }
  const syncCharts = Object.entries(WB_INSTANCES)
    .filter(([k]) => k !== 'summary_bar')
    .map(([, c]) => c);
  echarts.connect(syncCharts);
  wbFilter('bo', document.getElementById('btn-f-bo'));
}

function wbSetTheme(theme) {
  WB_THEME = theme;
  document.body.classList.toggle('theme-dark', theme === 'dark');
  document.getElementById('btn-theme-paper').classList.toggle('active', theme === 'paper');
  document.getElementById('btn-theme-dark').classList.toggle('active', theme === 'dark');
  wbInit();
}

function wbApplyVisibility() {
  const selected = {};
  WB_RUNS.forEach((r, i) => {
    selected[r.label] = WB_VISIBLE[i];
    selected[r.label + ' [proposals]'] = WB_VISIBLE[i] && WB_SHOW_PROPOSALS;
  });
  for (const [metric, chart] of Object.entries(WB_INSTANCES)) {
    if (metric === 'summary_bar') continue;
    chart.setOption({ legend: { selected } });
  }
}

function wbToggleProposals() {
  WB_SHOW_PROPOSALS = !WB_SHOW_PROPOSALS;
  const btn = document.getElementById('btn-cand');
  btn.classList.toggle('active', WB_SHOW_PROPOSALS);
  wbApplyVisibility();
}

function wbToggleRun(idx, checked) {
  WB_VISIBLE[idx] = checked;
  wbApplyVisibility();
}

function wbFilter(mode, btn) {
  if (btn) {
    btn.parentElement.querySelectorAll('.wb-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
  }
  WB_RUNS.forEach((r, i) => {
    if (mode === 'all') WB_VISIBLE[i] = true;
    else if (mode === 'bo') WB_VISIBLE[i] = (r.optimizer !== 'muon' && (!['1M','577K','64K','4K'].includes(r.ctx) || r.last_nll >= 12.1));
    else WB_VISIBLE[i] = (r.ctx === mode && (!['1M','577K','64K','4K'].includes(r.ctx) || r.last_nll >= 12.1));
  });
  document.querySelectorAll('.wb-run-check input').forEach((cb, i) => {
    cb.checked = WB_VISIBLE[i];
  });
  wbApplyVisibility();
}

function wbSetXScale(scaleType) {
  document.getElementById('btn-x-log').classList.toggle('active', scaleType === 'log');
  document.getElementById('btn-x-lin').classList.toggle('active', scaleType === 'value');
  for (const [metric, chart] of Object.entries(WB_INSTANCES)) {
    if (metric === 'summary_bar') continue;
    chart.setOption({ xAxis: { type: scaleType, scale: true } });
  }
}

function wbSetSmooth(val) {
  WB_SMOOTH = parseFloat(val) || 0.0;
  document.getElementById('wb-smooth-val').textContent = WB_SMOOTH.toFixed(2);
  for (const [metric, chart] of Object.entries(WB_INSTANCES)) {
    if (metric === 'summary_bar') continue;
    const rawOpt = WB_RAW_CHARTS[metric];
    if (!rawOpt || !rawOpt._origSeries) continue;
    const updated = rawOpt._origSeries.map(s => {
      if (s.type !== 'line' || WB_SMOOTH <= 0.001 || s.data.length <= 2) {
        return { name: s.name, step: s.step, data: s.data };
      }
      let ema = s.data[0][1];
      const smoothed = s.data.map(([x, y], idx) => {
        if (idx === 0) return [x, y];
        ema = WB_SMOOTH * ema + (1.0 - WB_SMOOTH) * y;
        return [x, ema];
      });
      return { name: s.name, step: false, data: smoothed };
    });
    chart.setOption({ series: updated });
  }
}

function wbHighlight(idx, on) {
  const name = WB_RUNS[idx]?.label;
  if (!name) return;
  for (const [metric, chart] of Object.entries(WB_INSTANCES)) {
    if (metric === 'summary_bar') continue;
    chart.dispatchAction({ type: on ? 'highlight' : 'downplay', seriesName: name });
  }
}

function wbOpenDiff(idx) {
  const card = document.getElementById('run-diff-' + idx);
  if (!card) return;
  const det = card.querySelector('details');
  if (det) det.open = true;
}

window.addEventListener('resize', () => {
  Object.values(WB_INSTANCES).forEach(c => c.resize());
});
window.addEventListener('DOMContentLoaded', wbInit);
