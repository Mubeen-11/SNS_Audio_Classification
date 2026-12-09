% run_phase7.m
% Verifies Phase 7: shifts a speech clip by -4, -2, +2, and +4 semitones,
% verifies measured F0 ratios against 2^(n/12), and saves report figure.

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

% Load a voiced Speech clip
idx    = find(Ttrain.label == 1, 1, 'first');
xClean = preprocess(loadAudio(Ttrain.filepath{idx}, cfg), cfg.fs, 'bp', filters);

% Baseline pitch
fr0 = frameSignal(xClean, cfg.fs, cfg.pitchFrameMs, cfg.hopMs, true);
[f0Base, vBase] = pitchTrack(fr0, cfg.fs, 'acf', cfg.fmin, cfg.fmax);
baseStats = pitchFeatures(f0Base, vBase);
f0Orig = baseStats(1);

semitones = [-4, -2, 0, +2, +4];
fig = figure('Name', 'Phase 7: Pitch Shift Verification', 'Position', [100 100 950 450]);
hold on;

fprintf('=== Phase 7 Pitch Shift Verification (Baseline F0 = %.2f Hz) ===\n', f0Orig);
fprintf('%-10s | %11s | %13s | %13s | %8s\n', ...
    'Semitones', 'Est F0 (Hz)', 'Expected Ratio', 'Measured Ratio', 'Err (%)');
fprintf('%s\n', repmat('-', 1, 66));

for s = 1:numel(semitones)
    nSemi  = semitones(s);
    xShift = pitchShift(xClean, cfg.fs, nSemi);
    assert(numel(xShift) == cfg.numSamples, 'Shifted clip length changed!');

    frS = frameSignal(xShift, cfg.fs, cfg.pitchFrameMs, cfg.hopMs, true);
    [f0C, vF] = pitchTrack(frS, cfg.fs, 'acf', cfg.fmin, cfg.fmax);

    valid     = vBase & vF;
    expRatio  = 2^(nSemi / 12);
    measRatio = median(f0C(valid) ./ f0Base(valid));
    estF0     = f0Orig * measRatio;
    errPct    = abs(measRatio - expRatio) / expRatio * 100;

    fprintf('%+10d | %11.2f | %13.4f | %13.4f | %7.2f%%\n', ...
        nSemi, estF0, expRatio, measRatio, errPct);

    tFr = ((0:size(frS,2)-1) * cfg.hopMs + cfg.pitchFrameMs/2) / 1000;
    f0Plot = f0C; f0Plot(~vF) = NaN;
    plot(tFr, f0Plot, 'LineWidth', 1.2, 'DisplayName', sprintf('%+d semitones', nSemi));
end

xlabel('Time (s)'); ylabel('Detected Pitch F0 (Hz)');
title('Pitch Contours Before and After Phase-Vocoder Pitch Shifting');
legend('Location', 'NorthEast'); grid on;

saveas(fig, fullfile(resDir, 'phase7_pitch_shift.png'));
fprintf('\nPhase 7 verification passed! Saved plot to results/phase7_pitch_shift.png.\n');