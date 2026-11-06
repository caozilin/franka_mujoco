"""Exercise the browser's execution filter against mixed and legacy manifests."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_viewer_execution_filter_and_selection() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the viewer JavaScript")
    app = Path(__file__).resolve().parents[1] / "tasktol/data/viewer/static/app.js"
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
function element() {
  return {
    children: [], classList: {add() {}, remove() {}},
    set innerHTML(value) { this.children = []; },
    appendChild(value) { this.children.push(value); },
    querySelector() { return element(); },
    addEventListener(name, callback) { this[name] = callback; },
    pause() {}, load() {}, removeAttribute() {},
  };
}
const elements = new Map();
global.document = {
  querySelector(selector) {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  },
  createElement: element,
};
global.location = {href: 'http://localhost/?dataset=mixed&episode=old'};
global.history = {replaceState(_, __, url) { location.href = url.href; }};
const source = fs.readFileSync(process.argv[1], 'utf8');
vm.runInThisContext(source.slice(0, source.indexOf('$("#playButton").addEventListener')));
(async () => {
  const nominal = {path: 'nominal', execution_variant: 'nominal', seed: 10};
  const tolerance = {path: 'tolerance', execution_variant: 'tolerance', seed: 20};
  const boundary = {path: 'boundary', trajectory_type: 'boundary_tolerance', seed: 30};
  const dataset = {
    source_type: 'dataset', relative_path: 'mixed/panda/task', robot: 'panda',
    episodes: [nominal, tolerance, boundary], episode_count: 3,
  };
  state.datasets = [dataset]; state.dataset = dataset;
  state.folder = folderForDataset(dataset);
  assert.equal(episodeExecutionType({trajectory_type: 'nominal'}, dataset), 'nominal');
  assert.equal(episodeExecutionType({trajectory_is_tolerance: true}, dataset), 'tolerance');
  assert.equal(episodeExecutionType({trajectory_is_tolerance: false}, dataset), 'nominal');
  assert.equal(episodeExecutionType({rotation_tolerance_rad: [1, 1]}, dataset), 'nominal');
  assert.equal(episodeExecutionType({}, {source_type: 'benchmark', tolerance_mode: 'off'}), 'nominal');
  assert.equal(episodeExecutionType({}, {source_type: 'benchmark', tolerance_mode: 'dataset-oracle'}), 'tolerance');
  assert.equal(folderForDataset({source_type: 'benchmark', relative_path: 'run/jobs/off/task_a'}),
    folderForDataset({source_type: 'benchmark', relative_path: 'run/jobs/off/task_b'}));
  assert.notEqual(folderForDataset({source_type: 'benchmark', relative_path: 'run/jobs/off/task_a'}),
    folderForDataset({source_type: 'benchmark', relative_path: 'run/jobs/policy-predicted/task_a'}));
  assert.deepEqual(filteredEpisodes(dataset), dataset.episodes);
  state.toleranceFilter = 'nominal';
  assert.deepEqual(filteredEpisodes(dataset), [nominal]);
  state.toleranceFilter = 'tolerance';
  assert.deepEqual(filteredEpisodes(dataset), [tolerance, boundary]);
  assert.equal(datasetFolders()[0].episodes, 2);

  const selected = [];
  selectEpisode = async index => { selected.push(index); state.episode = state.dataset.episodes[index]; };
  await selectDataset(0, 'nominal');
  assert.equal(selected.at(-1), 1); // Original manifest index, not filtered index.
  assert.equal(document.querySelector('#episodeCount').textContent, 2);
  document.querySelector('#episodeList').children[1].click();
  assert.equal(selected.at(-1), 2);
  await selectToleranceFilter('nominal');
  assert.equal(state.episode, nominal);
  assert.equal(new URL(location.href).searchParams.get('execution'), 'nominal');
  await selectToleranceFilter('all');
  assert.equal(state.episode, nominal);
  assert.equal(new URL(location.href).searchParams.has('execution'), false);
  assert.equal(document.querySelector('#episodeCount').textContent, 3);

  const other = {...dataset, relative_path: 'mixed/panda/other', episodes: [tolerance]};
  state.datasets.push(other);
  dataset.episodes = [nominal];
  await selectToleranceFilter('tolerance');
  assert.equal(state.dataset, other); // Find a match in the same folder.
  state.datasets = [dataset]; state.dataset = dataset;
  state.frames = [{}]; state.payload = {};
  await selectToleranceFilter('tolerance');
  assert.equal(state.episode, null);
  assert.equal(state.payload, null);
  assert.deepEqual(state.frames, []);
  assert.equal(document.querySelector('#episodeCount').textContent, 0);
  assert.equal(document.querySelector('#emptyState h2').textContent, '没有符合筛选条件的 episode');
  assert.equal(new URL(location.href).searchParams.has('episode'), false);
  assert.equal(dataset.episodes[0], nominal); // Never mutate manifest entries.

  // Compare sibling times at each level, not leaf times globally or names.
  const roll = (path, times) => ({source_type: 'benchmark', relative_path: path,
    directory_times: times, episodes: [], episode_count: 0});
  state.datasets = [
    roll('older/new_child/jobs/off/task', {'older': 100, 'older/new_child': 999}),
    roll('newer/z_old_child/jobs/off/task', {'newer': 200, 'newer/z_old_child': 10}),
    roll('newer/a_new_child/jobs/off/task', {'newer': 200, 'newer/a_new_child': 20}),
  ];
  assert.deepEqual(datasetFolders().map(folder => folder.path), [
    'newer/a_new_child/jobs/off', 'newer/z_old_child/jobs/off', 'older/new_child/jobs/off',
  ]);
  renderFolderList();
  assert.deepEqual(document.querySelector('#folderSelect').children.map(group => group.label), [
    'newer / a_new_child / jobs', 'newer / z_old_child / jobs', 'older / new_child / jobs',
  ]);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run([node, "-e", script, str(app)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
