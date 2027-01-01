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
    paused: true, currentTime: 0, readyState: 1,
    pause() { this.paused = true; }, play() { this.paused = false; return Promise.resolve(); },
    load() {}, removeAttribute(name) { delete this[name]; },
  };
}
const elements = new Map();
global.document = {
  querySelector(selector) {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  },
  querySelectorAll() { return []; },
  createElement: element,
};
global.location = {href: 'http://localhost/?dataset=mixed&episode=old', get search() {
  return new URL(this.href).search;
}};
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
  const realSelectEpisode = selectEpisode;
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

  const roll = (path, time, mode = 'off') => ({source_type: 'benchmark', relative_path: path,
    updated_at_unix_s: time, tolerance_mode: mode, episodes: [{path: 'rollout'}], episode_count: 1});
  const latest = roll('old_parent/jobs/off/task_b', 100);
  const older = roll('new_parent/jobs/tolerance/task', 50, 'dataset-oracle');
  const entries = [
    {...other, updated_at_unix_s: 900},
    older,
    roll('old_parent/jobs/off/task_a', 60),
    latest,
  ];
  const requests = [];
  fetchJSON = async url => {
    requests.push(url);
    const params = new URL(url, location.href).searchParams;
    return {datasets: params.has('dataset') ? entries.filter(item => item.relative_path === params.get('dataset')) : [...entries]};
  };
  location.href = 'http://localhost/';
  await loadDatasets();
  assert.deepEqual(requests.splice(0), ['/api/datasets?view=summary']);
  assert.equal(state.dataset, latest);
  assert.equal(state.episode.path, 'rollout');
  assert.deepEqual(datasetFolders().map(folder => folder.name), [
    'benchmark:old_parent/jobs/off', 'benchmark:new_parent/jobs/tolerance', 'dataset:mixed/panda',
  ]);
  assert.deepEqual(document.querySelector('#folderSelect').children.map(group => group.label), [
    'Rollouts', 'Datasets',
  ]);
  assert.deepEqual(state.datasets.filter(item => folderForDataset(item) === state.folder).map(item => item.relative_path), [
    'old_parent/jobs/off/task_b', 'old_parent/jobs/off/task_a',
  ]);

  const immediateFetch = fetchJSON;
  let finishCatalog;
  fetchJSON = url => {
    if (!url.endsWith('view=summary')) return immediateFetch(url);
    requests.push(url);
    return new Promise(resolve => { finishCatalog = resolve; });
  };
  state.catalogLoaded = false;
  state.datasets = [];
  state.dataset = state.episode = state.folder = null;
  location.href = 'http://localhost/?source=benchmark&dataset=new_parent/jobs/tolerance/task&episode=rollout';
  const opening = loadDatasets();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(requests.splice(0), [
    '/api/datasets?view=summary',
    '/api/datasets?dataset=new_parent%2Fjobs%2Ftolerance%2Ftask&source=benchmark',
  ]);
  assert.equal(state.dataset, older);
  assert.equal(state.episode.path, 'rollout');
  assert.equal(document.querySelector('#folderSelect').disabled, true);
  assert.equal(document.querySelector('#folderSelect').children.at(-1).textContent, '正在读取全部目录…');
  const selectionCount = selected.length;
  mainVideo.currentTime = 2;
  mainVideo.paused = false;
  finishCatalog({datasets: [...entries]});
  await opening;
  fetchJSON = immediateFetch;
  assert.equal(document.querySelector('#folderSelect').disabled, false);
  assert.equal(datasetFolders().length, 3);
  assert.equal(state.dataset, older);
  assert.equal(selected.length, selectionCount); // Loading the catalog does not reload the video.
  assert.equal(mainVideo.currentTime, 2);
  assert.equal(mainVideo.paused, false);
  const newcomer = roll('newest/jobs/policy-predicted/task', 86400 + 150, 'policy-predicted');
  entries.push(newcomer);
  const playingPath = state.episode.path;
  mainVideo.currentTime = 3;
  mainVideo.paused = false;
  await refreshCatalog();
  assert.deepEqual(requests.splice(0), ['/api/datasets?view=summary']);
  assert.equal(datasetFolders()[0].name, 'benchmark:newest/jobs/policy-predicted');
  assert.match(document.querySelector('#folderSelect').children[0].children[0].textContent, /1970.*newest/);
  assert.equal(state.dataset, older);
  assert.equal(state.episode.path, playingPath);
  assert.equal(mainVideo.currentTime, 3);
  assert.equal(mainVideo.paused, false);
  assert.equal(selected.length, selectionCount);
  document.hidden = true;
  await refreshCatalog();
  assert.deepEqual(requests, []);
  document.hidden = false;
  entries.pop();
  await loadDatasets({followLatest: true});
  assert.deepEqual(requests.splice(0), ['/api/datasets?view=summary']);
  assert.equal(state.dataset, latest);
  location.href = 'http://localhost/?execution=tolerance';
  await loadDatasets();
  assert.equal(state.dataset, older);

  // Video sources and controls are usable while trajectory requests are still pending.
  const pending = [];
  const second = {...boundary, frames: 20};
  const first = {...nominal, frames: 10};
  state.dataset = {...dataset, episodes: [first, second], frequency_hz: 10};
  selectEpisode = realSelectEpisode;
  fetchJSON = (url, {signal}) => new Promise(resolve => pending.push({url, signal, resolve}));
  const earlier = selectEpisode(0);
  assert.match(mainVideo.src, /episode=nominal&stream=main_rgb\.mp4/);
  assert.match(wristVideo.src, /episode=nominal&stream=wrist_rgb\.mp4/);
  assert.equal(document.querySelector('#timeline').max, 1);
  await togglePlayback();
  assert.equal(mainVideo.paused, false);
  assert.equal(wristVideo.paused, false);
  assert.equal(document.querySelector('#playButton').textContent, 'Ⅱ');
  const later = selectEpisode(1);
  assert.equal(pending[0].signal.aborted, true);
  assert.match(mainVideo.src, /episode=boundary&stream=main_rgb\.mp4/);
  pending[0].resolve({episode: {instruction: 'stale'}});
  await earlier;
  assert.equal(state.payload, null);
  pending[1].resolve({episode: {instruction: 'selected'}, trajectory: []});
  await later;
  assert.equal(state.payload.episode.instruction, 'selected');
  assert.equal(document.querySelector('#timeline').max, 2);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run([node, "-e", script, str(app)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
