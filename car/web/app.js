(() => {
  const $ = id => document.getElementById(id);
  const MODES = {
    IDLE: 'Đứng yên', DRIVE: 'Đang lái', PREVIEW: 'Phanh trước cua (bản đồ vòng)',
    COAST: 'Chạy theo bộ nhớ làn', HOLD: 'Tạm dừng',
  };
  const LIMITS = {
    max: 'Tốc độ tối đa', curve: 'Cua phía trước', visible: 'Tầm nhìn', steer: 'Góc lái',
    lap: 'Bản đồ vòng', blind: 'Mất làn tạm thời', short_view: 'Tầm nhìn ngắn', edge: 'Gần vạch (vùng đệm)',
  };
  let key = '';
  try {
    const m = location.hash.match(/key=([0-9a-f]+)/);
    if (m) { key = m[1]; sessionStorage.setItem('jnc-key', key); }
    else key = sessionStorage.getItem('jnc-key') || '';
  } catch (e) { /* storage blocked: key only from the link */ }

  let state = null, online = false, dirty = false, recording = null;
  const history = [];
  const fmt = (v, d, unit = '') => (v === null || v === undefined || !isFinite(v)) ? '—'
    : v.toLocaleString('vi-VN', {minimumFractionDigits: d, maximumFractionDigits: d}) + unit;

  async function post(path, body = {}) {
    const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Key': key},
      body: JSON.stringify(body)});
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || ('Lỗi ' + r.status));
    return data;
  }

  function note(id, text, error = false) {
    $(id).textContent = text || '';
    $(id).classList.toggle('error', !!error);
  }

  function render() {
    $('link').textContent = online ? 'Đã kết nối' : 'Mất kết nối';
    $('link').className = 'badge ' + (online ? 'ok' : 'bad');
    if (!state) return;
    const s = state;
    $('calib').textContent = s.calibrated ? 'Đã hiệu chuẩn' : 'Chưa hiệu chuẩn';
    $('calib').className = 'badge ' + (s.calibrated ? 'ok' : 'bad');
    $('chassis').textContent = s.chassis ? 'Khung xe sẵn sàng' : 'Khung xe chưa kết nối';
    $('chassis').className = 'badge ' + (s.chassis ? 'ok' : 'bad');
    $('mode').textContent = MODES[s.mode] || s.mode;
    $('reason').textContent = s.reason || '';
    $('s-cmd').textContent = fmt(s.speed_cmd, 2, ' m/s');
    $('s-meas').textContent = s.odom_ok ? fmt(s.speed_meas, 2, ' m/s') : 'không có';
    $('s-steer').textContent = fmt(s.steer_cmd * 180 / Math.PI, 1, '°');
    $('s-limit').textContent = s.running ? (LIMITS[s.limit] || '—') : '—';
    $('s-err').textContent = (s.lane_error_m === null ? '—' : fmt(Math.abs(s.lane_error_m) * 100, 1, ' cm')) +
      ' / ' + (s.clearance_m === null || s.clearance_m === undefined ? '—' : fmt(s.clearance_m * 100, 1, ' cm'));
    $('s-seen').textContent = fmt(s.seen_ahead_m, 2, ' m');
    const p = s.perception;
    $('s-fps').textContent = fmt(p.fps, 0, ' fps') + ' · GPU ' + fmt(p.infer_ms, 0, ' ms') +
      ' · làn ' + fmt(p.lane_ms, 0, ' ms') + ' · lái ' + fmt(p.control_ms, 1, ' ms');
    $('s-width').textContent = fmt(s.lane.lane_width_m, 2, ' m');
    $('s-lap').textContent = s.lap.lap_m ? fmt(s.lap.lap_m, 1, ' m') + ' · ' + s.lap.laps + ' vòng' : 'cần 2 vòng';
    $('s-gain').textContent = fmt(s.steer_gain, 2);
    $('s-temp').textContent = fmt(s.temperature_c, 0, ' °C');
    if (!dirty) {
      $('vmax').max = s.settings.max_speed;
      $('vmax').value = s.settings.v_max;
      $('alat').value = s.settings.a_lat;
      $('dead').value = s.settings.deadman_s;
      $('margin').value = Math.round((s.settings.edge_margin_m || 0) * 200) / 2;
      $('bend').value = Math.round((s.settings.bend_offset_m || 0) * 200) / 2;
      $('decel').value = s.settings.a_decel || 3;
      $('wide').value = Math.round((s.settings.entry_wide_m || 0) * 200) / 2;
    }
    $('wide-v').textContent = +$('wide').value ? fmt(+$('wide').value, 1, ' cm') : 'tắt';
    $('decel-v').textContent = fmt(+$('decel').value, 2, ' m/s²');
    $('bend-v').textContent = +$('bend').value ? fmt(+$('bend').value, 1, ' cm') : 'tắt';
    $('margin-v').textContent = +$('margin').value ? fmt(+$('margin').value, 1, ' cm') : 'tắt';
    $('vmax-v').textContent = fmt(+$('vmax').value, 2, ' m/s');
    $('alat-v').textContent = fmt(+$('alat').value, 1, ' m/s²');
    $('dead-v').textContent = +$('dead').value ? fmt(+$('dead').value, 1, ' s') : 'tắt';
    const canControl = online && (!s.require_key || !!key);
    $('start').disabled = !canControl || s.running || !s.calibrated;
    $('stop').disabled = !canControl;
    for (const id of ['apply', 'lapreset']) $(id).disabled = !canControl;
    $('calibrate').disabled = !canControl || s.running;
    if (s.require_key && !key) note('note', 'Chỉ xem. Mở đường link có khoá (#key=…) in trong terminal để điều khiển.', true);
  }

  function drawChart() {
    const c = $('chart'), ratio = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    if (!w) return;
    c.width = w * ratio; c.height = h * ratio;
    const g = c.getContext('2d');
    g.scale(ratio, ratio);
    const now = history.length ? history[history.length - 1].t : 0;
    const pts = history.filter(p => p.t >= now - 20);
    const vmax = Math.max(0.3, ...pts.map(p => Math.max(p.cmd, p.meas || 0)));
    const x = t => 36 + (t - (now - 20)) / 20 * (w - 44);
    const y = v => h - 18 - v / vmax * (h - 30);
    g.strokeStyle = '#2b323c'; g.fillStyle = '#9aa4b1'; g.font = '11px sans-serif';
    for (let i = 0; i <= 3; i++) {
      const v = vmax * i / 3;
      g.beginPath(); g.moveTo(36, y(v)); g.lineTo(w - 8, y(v)); g.stroke();
      g.fillText(v.toFixed(2), 2, y(v) + 4);
    }
    const line = (key, color, scale = 1, offset = 0) => {
      g.strokeStyle = color; g.lineWidth = 2; g.beginPath();
      let started = false;
      for (const p of pts) {
        if (p[key] === null || p[key] === undefined) { started = false; continue; }
        const yy = y(p[key] * scale + offset);
        if (started) g.lineTo(x(p.t), yy); else { g.moveTo(x(p.t), yy); started = true; }
      }
      g.stroke();
    };
    line('cmd', '#58a6ff');
    line('meas', '#3fb950');
    line('steer', '#d29922', vmax / 1.2, vmax / 2);
  }

  async function poll() {
    try {
      const r = await fetch('/api/state', {cache: 'no-store'});
      state = await r.json();
      online = true;
      history.push({t: state.time, cmd: state.speed_cmd, meas: state.odom_ok ? state.speed_meas : null, steer: state.steer_cmd});
      while (history.length > 400) history.shift();
      if (recording) recording.push([state.time, state.mode, state.speed_cmd, state.speed_meas, state.steer_cmd,
        state.limit, state.lane_error_m, state.seen_ahead_m, state.perception.fps, state.perception.infer_ms]);
    } catch (e) { online = false; }
    render();
    drawChart();
    setTimeout(poll, 100);
  }

  function heartbeat() {
    if (online && (key || (state && !state.require_key))) post('/api/heartbeat').catch(() => {});
    setTimeout(heartbeat, 300);
  }

  $('start').onclick = async () => {
    note('note', 'Đang bắt đầu…');
    try { await post('/api/start'); note('note', 'Đang lái tự động. Phím cách để dừng.'); }
    catch (e) { note('note', e.message, true); }
  };
  const stop = async () => {
    try { await post('/api/stop'); note('note', 'Đã dừng.'); } catch (e) { note('note', e.message, true); }
  };
  $('stop').onclick = stop;
  document.addEventListener('keydown', e => {
    if (e.code === 'Space' && e.target.tagName !== 'INPUT' && e.target.tagName !== 'SELECT') { e.preventDefault(); stop(); }
  });
  for (const id of ['vmax', 'alat', 'dead', 'margin', 'bend', 'decel', 'wide']) $(id).oninput = () => { dirty = true; render(); };
  $('apply').onclick = async () => {
    try {
      await post('/api/settings', {v_max: +$('vmax').value, a_lat: +$('alat').value, deadman_s: +$('dead').value,
                                   edge_margin_m: +$('margin').value / 100,
                                   bend_offset_m: +$('bend').value / 100, a_decel: +$('decel').value,
                                   entry_wide_m: +$('wide').value / 100});
      dirty = false; note('note', 'Đã lưu cài đặt.');
    } catch (e) { note('note', e.message, true); }
  };
  $('lapreset').onclick = async () => {
    try { await post('/api/lap/reset'); note('note', 'Xe sẽ học lại vòng đua.'); } catch (e) { note('note', e.message, true); }
  };
  $('calibrate').onclick = async () => {
    note('calib-note', 'Đang tìm tờ giấy…');
    try {
      const r = await post('/api/calibrate', {paper: $('paper').value, distance_m: +$('dist').value, lateral_m: +$('lat').value});
      note('calib-note', 'Xong. Mặt đất gần nhất thấy được cách trục sau ' + fmt(r.nearest_ground_m, 2, ' m') +
        (r.lane_width_m ? '. Bề rộng làn đo được ' + fmt(r.lane_width_m, 2, ' m') + '.' : '. Chưa đo được bề rộng làn, đang dùng giá trị cấu hình.') +
        ' ' + (r.lens || ''));
    } catch (e) { note('calib-note', e.message, true); }
  };
  $('rec').onclick = () => {
    if (recording) { $('rec').textContent = 'Ghi CSV'; $('save').disabled = !recording.length; window._csv = recording; recording = null; }
    else { recording = []; $('rec').textContent = 'Dừng ghi'; $('save').disabled = true; }
  };
  $('save').onclick = () => {
    const rows = [['time_s', 'mode', 'speed_cmd', 'speed_meas', 'steer_rad', 'limit', 'lane_error_m', 'seen_ahead_m', 'fps', 'infer_ms']]
      .concat(window._csv || []);
    const blob = new Blob([rows.map(r => r.join(',')).join('\n')], {type: 'text/csv'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'jetson-nano-claude-' + new Date().toISOString().replace(/[:.]/g, '-') + '.csv';
    a.click();
  };
  const video = $('video');
  const reconnect = () => { video.src = '/stream.mjpg?t=' + Date.now(); };
  video.onerror = () => setTimeout(reconnect, 1000);
  reconnect();
  window.addEventListener('resize', drawChart);
  poll();
  heartbeat();
})();
