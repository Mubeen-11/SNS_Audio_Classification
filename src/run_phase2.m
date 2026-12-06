% run_phase2.m
% Verifies Phase 2: plots Butterworth filter magnitude responses (saved to
% results/) and tests loadAudio + preprocess on Speech, Music, and Noise clips.

clear; clc; close all;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

cfg     = config();
filters = designFilters(cfg.fs);

resDir = fullfile(projectRoot, 'results');
if ~isfolder(resDir)
    mkdir(resDir);
end

%% 1. Plot Filter Magnitude Responses (for Report Section 3 & 4)
nPts = 1024;
[H_bp, f] = freqz(filters.bp.b, filters.bp.a, nPts, cfg.fs);
[H_lp, ~] = freqz(filters.lp.b, filters.lp.a, nPts, cfg.fs);
[H_hp, ~] = freqz(filters.hp.b, filters.hp.a, nPts, cfg.fs);

fig1 = figure('Name', 'Butterworth Filter Magnitude Responses', 'Position', [100 100 900 450]);
plot(f, 20*log10(abs(H_bp) + eps), 'LineWidth', 1.8); hold on;
plot(f, 20*log10(abs(H_lp) + eps), '--', 'LineWidth', 1.5);
plot(f, 20*log10(abs(H_hp) + eps), ':', 'LineWidth', 1.8);
yline(-3, 'k-.', '-3 dB Cutoff');
ylim([-80 5]); xlim([0 cfg.fs/2]);
xlabel('Frequency (Hz)'); ylabel('Magnitude (dB)');
title('4th-Order Butterworth Filter Responses (fs = 16 kHz)');
legend('Band-Pass (80 - 7000 Hz)', 'Low-Pass (3500 Hz)', 'High-Pass (300 Hz)', 'Location', 'SouthWest');
grid on;

saveas(fig1, fullfile(resDir, 'filter_responses.png'));

%% 2. Test loadAudio & preprocess on 1 clip per class from Phase 1 manifest
load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Ttrain');

fig2 = figure('Name', 'Phase 2 Preprocessing Check', 'Position', [120 120 1000 650]);
for c = 1:3
    idx  = find(Ttrain.label == c, 1, 'first');
    file = Ttrain.filepath{idx};

    xRaw   = loadAudio(file, cfg);
    xClean = preprocess(xRaw, cfg.fs, 'bp', filters);

    % Verify Phase 2 "Done When" assertions
    assert(isequal(size(xClean), [cfg.numSamples, 1]), 'Output is not 48000x1!');
    assert(abs(mean(xClean)) < 1e-4, 'DC offset not removed!');
    assert(abs(max(abs(xClean)) - 1.0) < 1e-4, 'Peak amplitude is not 1!');

    fprintf('Class %d (%s) | Samples: %d | Mean: %.2e | Peak: %.4f\n', ...
        c, cfg.classes{c}, numel(xClean), mean(xClean), max(abs(xClean)));

    t = (0:numel(xClean)-1) / cfg.fs;
    subplot(3, 1, c);
    plot(t, xClean);
    xlabel('Time (s)'); ylabel('Amplitude');
    title(sprintf('Preprocessed (%s): %s', cfg.classes{c}, Ttrain.subClass{idx}), 'Interpreter', 'none');
    grid on;
end

fprintf('\nPhase 2 verification passed! Saved filter_responses.png to results/.\n');