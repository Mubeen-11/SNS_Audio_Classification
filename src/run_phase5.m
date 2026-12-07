% run_phase5.m
% Verifies Phase 5: benchmarks pitchACF, pitchCepstrum, and pitchHPS on
% synthetic 110 Hz harmonic tone, white noise, and real dataset clips.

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

%% 1. Synthetic Ground-Truth Test (F0 = 110 Hz + harmonics)
t       = (0 : cfg.numSamples-1)' / cfg.fs;
f0True  = 110;
xSynth  = 1.0*sin(2*pi*f0True*t) + 0.5*sin(2*pi*2*f0True*t) + 0.25*sin(2*pi*3*f0True*t);
xSynth  = xSynth / max(abs(xSynth));
frSynth = frameSignal(xSynth, cfg.fs, cfg.pitchFrameMs, cfg.hopMs, true);

methods = {'acf', 'cepstrum', 'hps'};
fprintf('=== Phase 5 Synthetic Pitch Verification (Ground Truth = 110.0 Hz) ===\n');

for m = 1:numel(methods)
    [f0C, vF] = pitchTrack(frSynth, cfg.fs, methods{m}, cfg.fmin, cfg.fmax);
    pf     = pitchFeatures(f0C, vF);
    errPct = abs(pf(1) - f0True) / f0True * 100;
    fprintf('Method: %-9s | Est F0: %6.2f Hz | Error: %5.2f%% | Voiced: %.2f\n', ...
        upper(methods{m}), pf(1), errPct, pf(3));
    assert(errPct < 2.5, '%s error exceeded 2.5%% on synthetic signal!', methods{m});
end

%% 2. White Noise Rejection Check
rng(42);
xNoise    = randn(cfg.numSamples, 1);
frNoise   = frameSignal(xNoise, cfg.fs, cfg.pitchFrameMs, cfg.hopMs, true);
[f0N, vN] = pitchTrack(frNoise, cfg.fs, 'acf', cfg.fmin, cfg.fmax);
pfNoise   = pitchFeatures(f0N, vN);
fprintf('\nWhite Noise Voiced Ratio (ACF): %.3f (should be near 0)\n', pfNoise(3));

%% 3. Real Clips Pitch Contours (Speech vs Music vs Noise)
load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Ttrain');
fig = figure('Name', 'Phase 5: Pitch Contours Across Classes', 'Position', [100 100 1100 420]);

for c = 1:3
    idx    = find(Ttrain.label == c, 1, 'first');
    xClean = preprocess(loadAudio(Ttrain.filepath{idx}, cfg), cfg.fs, 'bp', filters);
    fr40   = frameSignal(xClean, cfg.fs, cfg.pitchFrameMs, cfg.hopMs, true);

    [f0A, vA] = pitchTrack(fr40, cfg.fs, 'acf',      cfg.fmin, cfg.fmax);
    [f0C, vC] = pitchTrack(fr40, cfg.fs, 'cepstrum', cfg.fmin, cfg.fmax);
    [f0H, vH] = pitchTrack(fr40, cfg.fs, 'hps',      cfg.fmin, cfg.fmax);

    tFr = ((0:size(fr40,2)-1) * cfg.hopMs + cfg.pitchFrameMs/2) / 1000;
    f0A(~vA) = NaN;
    f0C(~vC) = NaN;
    f0H(~vH) = NaN;

    subplot(1, 3, c);
    plot(tFr, f0A, 'o-', 'MarkerSize', 3, 'LineWidth', 1.1); hold on;
    plot(tFr, f0C, 's-', 'MarkerSize', 3, 'LineWidth', 1.1);
    plot(tFr, f0H, '^-', 'MarkerSize', 3, 'LineWidth', 1.1);
    ylim([50 520]); xlabel('Time (s)'); ylabel('Pitch F0 (Hz)');
    title(sprintf('%s Pitch Contour', cfg.classes{c}));
    legend('ACF', 'Cepstrum', 'HPS', 'Location', 'NorthEast');
    grid on;
end

saveas(fig, fullfile(resDir, 'phase5_pitch_contours.png'));
fprintf('Saved pitch contours plot to results/phase5_pitch_contours.png.\n');