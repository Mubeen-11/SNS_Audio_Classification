% run_phase4.m
% Verifies Phase 4: extracts Energy, RMS, and ZCR features and plots
% RMS and ZCR contours across time for Speech, Music, and Noise.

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

fig = figure('Name', 'Phase 4: Time-Domain Features (RMS & ZCR)', 'Position', [100 100 1100 650]);

fprintf('=== Phase 4 Time-Domain Feature Verification ===\n');
fprintf('%-8s | %8s %8s | %8s %8s | %8s %8s\n', ...
    'Class', 'meanE', 'stdE', 'meanRMS', 'stdRMS', 'meanZCR', 'stdZCR');
fprintf('%s\n', repmat('-', 1, 68));

for c = 1:3
    idx    = find(Ttrain.label == c, 1, 'first');
    xRaw   = loadAudio(Ttrain.filepath{idx}, cfg);
    xClean = preprocess(xRaw, cfg.fs, 'bp', filters);
    frames = frameSignal(xClean, cfg.fs, cfg.frameMs, cfg.hopMs, true);

    % Extract 1x6 summary vector
    feat = timeFeatures(frames);
    assert(numel(feat) == 6 && all(isfinite(feat)), 'Invalid timeFeatures output!');

    fprintf('%-8s | %8.3f %8.3f | %8.4f %8.4f | %8.4f %8.4f\n', ...
        cfg.classes{c}, feat(1), feat(2), feat(3), feat(4), feat(5), feat(6));

    % Compute frame-by-frame contours for visualization
    [frameLen, nFrames] = size(frames);
    tFrames = ((0:nFrames-1) * cfg.hopMs + cfg.frameMs/2) / 1000;
    rmsContour = sqrt(mean(frames.^2, 1));
    s = sign(frames); s(s == 0) = 1;
    zcrContour = sum(abs(diff(s, 1, 1)), 1) / (2 * (frameLen - 1));

    % Top row: RMS over time
    subplot(2, 3, c);
    plot(tFrames, rmsContour, 'LineWidth', 1.2);
    xlabel('Time (s)'); ylabel('RMS Amplitude');
    title(sprintf('%s: Short-Time RMS', cfg.classes{c}));
    ylim([0 0.6]); grid on;

    % Bottom row: ZCR over time
    subplot(2, 3, c + 3);
    plot(tFrames, zcrContour, 'Color', [0.85 0.33 0.1], 'LineWidth', 1.2);
    xlabel('Time (s)'); ylabel('ZCR');
    title(sprintf('%s: Zero-Crossing Rate', cfg.classes{c}));
    ylim([0 0.6]); grid on;
end

saveas(fig, fullfile(resDir, 'phase4_time_features.png'));
fprintf('\nPhase 4 verification passed! Saved plot to results/phase4_time_features.png.\n');