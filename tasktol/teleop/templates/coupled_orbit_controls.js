// Local, upright orbit controls. No inertia, roll, network or dependencies.
function bindCoupledOrbitControls(canvas, view, draw, hover, save, size) {
  const pitchMin = -Math.PI / 2 + 0.08, pitchMax = Math.PI / 2 - 0.08;
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  view.yaw = Number.isFinite(view.yaw) ? view.yaw : -0.85;
  view.pitch = clamp(Number.isFinite(view.pitch) ? view.pitch : 0.64, pitchMin, pitchMax);
  view.zoom = clamp(Number.isFinite(view.zoom) ? view.zoom : 1, 0.4, 4);
  let drag = null, frame = null;
  const changed = () => {
    view.updatedAt = Math.max(Date.now(), (view.updatedAt || 0) + 1);
    if (frame === null) frame = requestAnimationFrame(() => { frame = null; draw(); });
  };
  const flush = () => {
    if (frame !== null) { cancelAnimationFrame(frame); frame = null; }
    draw();
  };
  const start = event => {
    if (drag || event.isPrimary === false || ![0, 1, 2].includes(event.button)) return;
    event.preventDefault();
    const rect = canvas.getBoundingClientRect(), dimensions = size();
    drag = {
      id: event.pointerId, x: event.clientX, y: event.clientY,
      scaleX: dimensions.width / (rect.width || dimensions.width),
      scaleY: dimensions.height / (rect.height || dimensions.height),
      sensitivity: Math.PI / Math.max(420, dimensions.height),
      yaw: view.yaw, pitch: view.pitch, panX: view.panX, panY: view.panY,
      pan: event.button !== 0 || event.shiftKey, moved: false,
    };
    canvas.classList.add('is-dragging');
    if (event.pointerId !== undefined) canvas.setPointerCapture(event.pointerId);
  };
  const move = event => {
    if (!drag) { hover(event); return; }
    if (drag.id !== undefined && event.pointerId !== drag.id) return;
    event.preventDefault();
    const dx = (event.clientX - drag.x) * drag.scaleX;
    const dy = (event.clientY - drag.y) * drag.scaleY;
    if (!drag.moved && Math.hypot(dx, dy) < 3) return;
    drag.moved = true;
    if (drag.pan) {
      view.panX = drag.panX + dx; view.panY = drag.panY + dy;
    } else {
      // Left drag rotates clockwise when seen from above (+Z).
      view.yaw = drag.yaw + dx * drag.sensitivity;
      // Grab the near side: down raises the camera, up lowers it.
      view.pitch = clamp(drag.pitch + dy * drag.sensitivity, pitchMin, pitchMax);
    }
    changed();
  };
  const finish = (event, cancelled = false) => {
    if (!drag || (drag.id !== undefined && event.pointerId !== drag.id)) return;
    const previous = drag; drag = null;
    canvas.classList.remove('is-dragging');
    if (previous.id !== undefined && canvas.hasPointerCapture?.(previous.id)) {
      canvas.releasePointerCapture(previous.id);
    }
    flush();
    if (previous.moved) save();
    else if (!cancelled) hover(event);
  };
  if (typeof window.PointerEvent === 'function') {
    canvas.onpointerdown = start;
    canvas.onpointermove = move;
    canvas.onpointerup = finish;
    canvas.onpointercancel = event => finish(event, true);
    canvas.onlostpointercapture = event => finish(event, true);
  } else {
    // Only one event family is active; mouse fallback keeps capture via window.
    canvas.onmousedown = start;
    canvas.onmousemove = event => { if (!drag) hover(event); };
    window.addEventListener('mousemove', event => { if (drag) move(event); });
    window.addEventListener('mouseup', finish);
  }
  canvas.oncontextmenu = event => event.preventDefault();
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? size().height : 1);
    view.zoom = clamp(view.zoom * Math.exp(-clamp(delta, -240, 240) * 0.001), 0.4, 4);
    changed(); flush(); save();
  }, { passive: false });
  return { isDragging: () => drag !== null };
}
