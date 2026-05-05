/* =========================================================
   Intraday Trend-Following Dashboard — app.js
   Loads dashboard.json then builds all charts.
   ========================================================= */

(async function main() {
  // ---------- Highcharts global theme: dark mode ----------
  Highcharts.setOptions({
    chart: {
      backgroundColor: 'transparent',
      style: { fontFamily: '-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif' },
    },
    title:    { style: { color: '#e6ebef', fontSize: '14px' } },
    subtitle: { style: { color: '#94a3b8' } },
    xAxis: {
      labels: { style: { color: '#94a3b8' } },
      lineColor: '#2a3441', tickColor: '#2a3441',
      gridLineColor: '#2a3441',
    },
    yAxis: {
      labels: { style: { color: '#94a3b8' } },
      gridLineColor: '#2a3441',
      title: { style: { color: '#94a3b8' } },
    },
    legend: { itemStyle: { color: '#e6ebef' }, itemHoverStyle: { color: 'white' } },
    tooltip: {
      backgroundColor: '#1a2027', borderColor: '#2a3441',
      style: { color: '#e6ebef' },
    },
    rangeSelector: {
      buttonTheme: {
        fill: '#252e38', stroke: '#2a3441',
        style: { color: '#e6ebef' },
        states: {
          hover:    { fill: '#2a3441', style: { color: '#fff' } },
          select:   { fill: '#9467bd', style: { color: '#fff' } },
          disabled: { style: { color: '#555' } },
        },
      },
      inputBoxBorderColor: '#2a3441',
      inputStyle: { color: '#e6ebef', backgroundColor: '#1a2027' },
      labelStyle: { color: '#94a3b8' },
    },
    navigator: {
      maskFill: 'rgba(148,103,189,0.15)',
      outlineColor: '#2a3441',
      series: { color: '#9467bd', lineColor: '#9467bd' },
      xAxis: { gridLineColor: '#2a3441', labels: { style: { color: '#94a3b8' } } },
    },
    scrollbar: { barBackgroundColor: '#252e38', trackBackgroundColor: '#1a2027' },
  });

  // ---------- Model colors ----------
  const COLORS = {
    Baseline: '#777777',
    OLS:      '#1f77b4',
    Ridge:    '#ff7f0e',
    Lasso:    '#2ca02c',
    LightGBM: '#d62728',
    LSTM:     '#9467bd',
  };

  // ---------- Load data ----------
  let data;
  try {
    const resp = await fetch('data/dashboard.json');
    data = await resp.json();
  } catch (e) {
    document.body.innerHTML =
      '<div style="padding:40px; text-align:center;">' +
      '<h1>Failed to load data</h1>' +
      '<p>Run <code>python notebooks/06_export_for_webapp.py</code> first.</p>' +
      '<p style="color:#888;margin-top:16px">' + e + '</p></div>';
    return;
  }

  // ---------- Populate ticker selector ----------
  const tickerSel = document.getElementById('tickerSelect');
  data.metadata.tickers.forEach(tk => {
    const opt = document.createElement('option');
    opt.value = tk; opt.textContent = tk;
    tickerSel.appendChild(opt);
  });

  // ===========================================================
  // 1. Portfolio equity curves
  // ===========================================================
  Highcharts.stockChart('portfolioChart', {
    title: { text: 'OOS portfolio equity — uniform asset weighting' },
    yAxis: { title: { text: 'Equity (base 1)' }, opposite: false },
    rangeSelector: {
      buttons: [
        { type: 'day', count: 1, text: '1d' },
        { type: 'day', count: 3, text: '3d' },
        { type: 'all', text: 'All' },
      ],
      selected: 2,
    },
    legend: { enabled: true, align: 'center' },
    tooltip: { valueDecimals: 4, split: true },
    plotOptions: {
      series: { marker: { enabled: false }, lineWidth: 2 },
    },
    series: data.metadata.models.map(m => ({
      name: m,
      data: data.portfolio_equity[m],
      color: COLORS[m],
      lineWidth: m === 'LSTM' ? 3 : (m === 'Baseline' ? 2.4 : 1.6),
      type: 'line',
    })),
  });

  // ===========================================================
  // 2. Per-asset price chart with position overlay
  // ===========================================================
  let priceChart = null, equityChart = null;

  function renderTicker(ticker, model) {
    const ohlc = data.tickers[ticker].ohlc;
    const positions = data.positions[ticker][model];

    // Build "long" / "short" position bands as zone-coloured area
    // Strategy: separate series for +1, 0, -1 stretches using
    // null-padding so Highcharts draws disjoint segments.
    const longSeries  = positions.map(([t, p]) => [t, p > 0 ? 1 : null]);
    const shortSeries = positions.map(([t, p]) => [t, p < 0 ? -1 : null]);

    if (priceChart) priceChart.destroy();
    priceChart = Highcharts.stockChart('priceChart', {
      title:   { text: `${ticker} — OOS bars + ${model} positions` },
      yAxis: [
        { labels: { align: 'left' }, title: { text: 'Price' },
          height: '70%', resize: { enabled: true }, opposite: false },
        { labels: { align: 'left' }, title: { text: 'Position' },
          top: '72%', height: '28%', offset: 0,
          min: -1.4, max: 1.4, opposite: false,
          plotLines: [{ value: 0, color: '#555', width: 1 }] },
      ],
      rangeSelector: {
        buttons: [
          { type: 'hour', count: 6, text: '6h' },
          { type: 'day',  count: 1, text: '1d' },
          { type: 'day',  count: 3, text: '3d' },
          { type: 'all', text: 'All' },
        ],
        selected: 3,
      },
      tooltip: { split: true },
      series: [
        {
          type: 'candlestick', name: ticker, data: ohlc,
          color: '#e74c3c', upColor: '#2ecc71',
          lineColor: '#e74c3c', upLineColor: '#2ecc71',
          yAxis: 0,
        },
        {
          type: 'area', name: 'Long',  data: longSeries,
          color: '#2ecc71', fillOpacity: 0.55, lineWidth: 0,
          yAxis: 1, threshold: 0, step: 'left',
        },
        {
          type: 'area', name: 'Short', data: shortSeries,
          color: '#e74c3c', fillOpacity: 0.55, lineWidth: 0,
          yAxis: 1, threshold: 0, step: 'left',
        },
      ],
    });

    // Equity comparison for this ticker
    if (equityChart) equityChart.destroy();
    equityChart = Highcharts.stockChart('equityCompareChart', {
      title: { text: `${ticker} — OOS equity per model (base 1)` },
      yAxis: { title: { text: 'Equity' } },
      rangeSelector: {
        buttons: [
          { type: 'day', count: 1, text: '1d' },
          { type: 'day', count: 3, text: '3d' },
          { type: 'all', text: 'All' },
        ],
        selected: 2,
      },
      legend: { enabled: true, align: 'center' },
      tooltip: { valueDecimals: 4, split: true },
      plotOptions: { series: { marker: { enabled: false } } },
      series: data.metadata.models.map(m => ({
        name: m,
        data: data.equity[ticker][m],
        color: COLORS[m],
        lineWidth: m === 'LSTM' ? 3 : (m === 'Baseline' ? 2.2 : 1.5),
        type: 'line',
      })),
    });
  }

  // Initial render + listeners
  renderTicker(data.metadata.tickers[0], 'LSTM');
  tickerSel.addEventListener('change', () =>
    renderTicker(tickerSel.value, document.getElementById('modelSelect').value)
  );
  document.getElementById('modelSelect').addEventListener('change', () =>
    renderTicker(tickerSel.value, document.getElementById('modelSelect').value)
  );

  // ===========================================================
  // 3. Metrics table
  // ===========================================================
  const tbody = document.querySelector('#metricsTable tbody');
  const fmtPct = v => (v * 100).toFixed(2) + '%';
  const cellClass = v => v > 0 ? 'cell-pos' : (v < 0 ? 'cell-neg' : '');
  data.metrics.forEach(row => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${row.Ticker}</strong></td>
      <td><span style="color:${COLORS[row.Model]}">●</span> ${row.Model}</td>
      <td class="${cellClass(row.TotalReturn)}">${fmtPct(row.TotalReturn)}</td>
      <td class="${cellClass(row.Sharpe)}">${row.Sharpe.toFixed(2)}</td>
      <td class="cell-neg">${fmtPct(row.MaxDD)}</td>
      <td class="${cellClass(row.Sortino)}">${row.Sortino.toFixed(2)}</td>
      <td>${row.AvgDailyTrades.toFixed(1)}</td>
    `;
    tbody.appendChild(tr);
  });

  // ===========================================================
  // 4. PnL Gain heatmap
  // ===========================================================
  const tickers = data.metadata.tickers;
  const mlModels = ['LSTM', 'OLS', 'Ridge', 'Lasso', 'LightGBM'];
  const heatmapData = [];
  data.pnl_gain.forEach(d => {
    const xi = mlModels.indexOf(d.Model);
    const yi = tickers.indexOf(d.Ticker);
    if (xi >= 0 && yi >= 0) {
      heatmapData.push([xi, yi, +(d.Value * 100).toFixed(2)]);
    }
  });

  Highcharts.chart('pnlGainHeatmap', {
    chart: { type: 'heatmap', backgroundColor: 'transparent' },
    title: { text: 'PnL Gain over baseline (% of initial equity)' },
    xAxis: { categories: mlModels, lineColor: '#2a3441',
             labels: { style: { color: '#e6ebef', fontSize: '13px' } } },
    yAxis: { categories: tickers, reversed: true,
             title: null,
             labels: { style: { color: '#e6ebef', fontSize: '13px' } } },
    colorAxis: {
      stops: [
        [0,    '#c0392b'],
        [0.5,  '#1a2027'],
        [1,    '#27ae60'],
      ],
      min: -2, max: 2,
      labels: { style: { color: '#94a3b8' } },
    },
    legend: { align: 'right', layout: 'vertical', margin: 0, verticalAlign: 'middle',
              y: 0, symbolHeight: 250, itemStyle: { color: '#e6ebef' } },
    tooltip: {
      formatter: function () {
        return `<b>${tickers[this.point.y]}</b> &times; <b>${mlModels[this.point.x]}</b><br/>` +
               `PnL Gain: <b>${this.point.value > 0 ? '+' : ''}${this.point.value}%</b>`;
      },
    },
    series: [{
      name: 'PnL Gain',
      borderWidth: 1, borderColor: '#0f1419',
      data: heatmapData,
      dataLabels: {
        enabled: true,
        color: '#fff',
        style: { fontWeight: 600, textOutline: 'none', fontSize: '12px' },
        formatter: function () {
          return (this.point.value > 0 ? '+' : '') + this.point.value;
        },
      },
    }],
    credits: { enabled: false },
  });

})();
