% run_phase3.m
% Verifies Phase 3: checks frame counts for 25 ms and 40 ms windows and
% plots raw vs. Hamming-tapered frames side by side.

clear; clc; close all;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

cfg     = config();
filters = designFilters(cfg.fs);
load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Ttrain');

resDir = fullfile(projectRoot, 'results');
if ~isfolder(resDir)
    mkdir(resDir);
end

% Load and preprocess one Speech clip
idx    = find(Ttrain.label == 1, 1, 'first');
xRaw   = loadAudio(Ttrain.filepath{idx}, cfg);
xClean = preprocess(xRaw, cfg.fs, 'bp', filters);

% 1. Test 25 ms framing (general features) and 40 ms framing (pitch)
frames25Raw = frameSignal(xClean, cfg.fs, cfg.frameMs, cfg.hopMs, false);
frames25Win = frameSignal(xClean, cfg.fs, cfg.frameMs, cfg.hopMs, true);
frames40Win = frameSignal(xClean, cfg.fs, cfg.pitchFrameMs, cfg.hopMs, true);

% Verify exact dimensions against formula: 1 + floor((N - frameLen) / hop)
expectedLen25 = round(cfg.fs * cfg.frameMs / 1000);      % 400
expectedCnt25 = 1 + floor((cfg.numSamples - expectedLen25) / round(cfg.fs * cfg.hopMs / 1000)); % 298

expectedLen40 = round(cfg.fs * cfg.pitchFrameMs / 1000); % 640
expectedCnt40 = 1 + floor((cfg.numSamples - expectedLen40) / round(cfg.fs * cfg.hopMs / 1000)); % 297

assert(isequal(size(frames25Win), [expectedLen25, expectedCnt25]), '25 ms frame dimensions mismatch!');
assert(isequal(size(frames40Win), [expectedLen40, expectedCnt40]), '40 ms frame dimensions mismatch!');

fprintf('=== Phase 3 Framing & Windowing Verification ===\n');
fprintf('25 ms frames : [%d x %d] (matches formula)\n', size(frames25Win, 1), size(frames25Win, 2));
fprintf('40 ms frames : [%d x %d] (matches formula)\n', size(frames40Win, 1), size(frames40Win, 2));

% 2. Plot a voiced speech frame before vs after Hamming windowing
[~, activeCol] = max(sum(frames25Raw.^2, 1)); % Pick highest-energy frame
tFrame = (0:expectedLen25-1) / cfg.fs * 1000;

fig = figure('Name', 'Phase 3: Rectangular vs Hamming Windowed Frame', 'Position', [120 120 900 420]);
subplot(1, 2, 1);
plot(tFrame, frames25Raw(:, activeCol), 'LineWidth', 1.3);
xlabel('Time within frame (ms)'); ylabel('Amplitude');
title(sprintf('Frame %d: Unwindowed (Sharp Edges)', activeCol));
grid on;

subplot(1, 2, 2);
plot(tFrame, frames25Win(:, activeCol), 'LineWidth', 1.3); hold on;
plot(tFrame, hamming(expectedLen25) * max(abs(frames25Raw(:, activeCol))), 'r--', 'LineWidth', 1.1);
xlabel('Time within frame (ms)'); ylabel('Amplitude');
title(sprintf('Frame %d: Hamming Windowed (Tapered)', activeCol));
legend('Windowed Frame', 'Hamming Envelope');
grid on;

saveas(fig, fullfile(resDir, 'phase3_windowing.png'));
fprintf('Saved windowing verification plot to results/phase3_windowing.png.\n');