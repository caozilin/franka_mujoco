// Restore choices by metric identity, not the position of a retired metric.
function coupledMetricSelection(item, stored) {
  if (!Array.isArray(stored?.metrics) || stored.metrics.length !== 4) return [true,false,false,false];
  const oldKeys = stored.metricKeys || ['velocity','acceleration','jerk','manipulability'];
  return item.metrics.map(metric => Boolean(stored.metrics[oldKeys.indexOf(metric.key)]));
}

// Different units share a percent-change scale only when overlaid.
function coupledMetricLayers(item, selected) {
  const active = item.metrics.filter((metric, index) => selected[index]);
  const relative = active.length > 1;
  const layers = active.filter(metric => !relative || metric.nominal !== 0).map(metric => {
    const point = p => ({...p, z: relative ? p.relative : p.z});
    return {...metric, points: metric.points.map(point), best: metric.best ? point(metric.best) : null,
      colorIndex: item.metrics.indexOf(metric)};
  });
  const zs = [0, ...layers.flatMap(layer => layer.points.map(point => point.z))];
  const low = Math.min(...zs), high = Math.max(...zs);
  const pad = Math.max((high-low)*0.1, relative ? 0.1 : 0.001);
  const label = relative ? '相对名义指标变化 (%)' : active.length ?
    'Δ'+active[0].label+(active[0].unit ? ' ('+active[0].unit+')' : '') : '请选择指标';
  return {layers, relative, label, bounds: [low-pad, high+pad],
    unavailable: relative ? active.filter(metric => metric.nominal === 0).map(metric => metric.label) : []};
}
