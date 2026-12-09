% run_phase6.m
% Verifies Phase 6: validates Mel filterbank shape with a 1 kHz sine test,
% inspects MFCC heatmaps across Speech/Music/Noise, and checks spectral features.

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

% Resolve config field names cleanly
if isfield(cfg, 'numMelFilt'), nFilt = cfg.numMelFilt; else, nFilt = cfg.nMelFilters; end
if isfield(cfg, 'numMFCC'),    nCoef = cfg.numMFCC;    else, nCoef = cfg.nMFCC;       end

%% 1. Validate Mel Filterbank Shape & 1 kHz Sine Response
fb = melFilterbank(nFilt, cfg.nfft, cfg.fs);
f  = (0 : cfg.nfft/2) * cfg.fs / cfg.nfft;

fig1 = figure('Name', 'Phase 6: Mel Filterbank Validation', 'Position', [100 100 950 420]);
subplot(1, 2, 1);
plot(f, fb', 'LineWidth', 1.1);
xlabel('Frequency (Hz)'); ylabel('Filter Gain');
title(sprintf('%d Triangular Mel Filters (0 - %d Hz)', nFilt, cfg.fs/2));
xlim([0 cfg.fs/2]); grid on;

% Feed a pure 1 kHz sine wave and verify energy lands in the ~1 kHz filter
t         = (0 : cfg.numSamples-1)' / cfg.fs;
xSine     = sin(2*pi*1000*t);
frSine    = frameSignal(xSine, cfg.fs, cfg.frameMs, cfg.hopMs, true);
P_sine    = abs(fft(frSine(:, 10), cfg.nfft)).^2 / cfg.nfft;
melEnergy = fb * P_sine(1 : cfg.nfft/2 + 1);
[~, peakFilt] = max(melEnergy);

subplot(1, 2, 2);
bar(1:nFilt, melEnergy);
xlabel('Mel Filter Index'); ylabel('Filter Output Energy');
title(sprintf('1 kHz Sine Response (Peaks at Filter #%d)', peakFilt));
grid on;

saveas(fig1, fullfile(resDir, 'phase6_mel_filterbank.png'));

%% 2. Compare MFCCs & Spectral Features on Speech, Music, and Noise
load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Ttrain');
fig2 = figure('Name', 'Phase 6: MFCC Heatmaps Across Classes', 'Position', [120 120 1100 420]);

fprintf('=== Phase 6 Spectral & MFCC Feature Verification ===\n');
fprintf('%-8s | %9s %9s %8s %8s | %s\n', ...
    'Class', 'Centroid', 'Rolloff', 'Flux', 'Flatness', 'MFCC Vec Len');
fprintf('%s\n', repmat('-', 1, 68));

for c = 1:3
    idx    = find(Ttrain.label == c, 1, 'first');
    xClean = preprocess(loadAudio(Ttrain.filepath{idx}, cfg), cfg.fs, 'bp', filters);
    fr25   = frameSignal(xClean, cfg.fs, cfg.frameMs, cfg.hopMs, true);

    [mfccMat, ~, mfccFeat] = computeMFCC(fr25, cfg.fs, nCoef, nFilt, cfg.nfft);
    specFeat = spectralFeatures(fr25, cfg.fs, cfg.nfft);

    assert(isequal(size(mfccMat, 1), nCoef), 'MFCC row count mismatch!');
    assert(numel(mfccFeat) == 4 * nCoef && all(isfinite(mfccFeat)), 'Invalid MFCC summary!');
    assert(numel(specFeat) == 8 && all(isfinite(specFeat)), 'Invalid spectral features!');

    fprintf('%-8s | %7.1fHz %7.1fHz %8.4f %8.4f | %d\n', ...
        cfg.classes{c}, specFeat(1), specFeat(3), specFeat(5), specFeat(7), numel(mfccFeat));

    subplot(1, 3, c);
    imagesc(mfccMat(2:end, :)); % Plot coeffs 2..13 for better visual contrast
    axis xy; colorbar;
    xlabel('Frame Index'); ylabel('MFCC Coefficient (2-13)');
    title(sprintf('%s MFCCs', cfg.classes{c}));
end

saveas(fig2, fullfile(resDir, 'phase6_mfcc_comparison.png'));
fprintf('\nPhase 6 verification passed! Saved plots to results/.\n');