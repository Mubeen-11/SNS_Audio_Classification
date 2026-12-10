% run_phase11.m
% Executes Phase 11: verifies addFading SNR accuracy, sweeps Nakagami-m
% (m = 0.5, 1.0 [Rayleigh], 2.0) across SNR = [20, 10, 5, 0] dB over multiple
% seeds, and saves Accuracy vs. SNR curves and CSV table to results/.

clear; clc; close all;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

cfg     = config();
filters = designFilters(cfg.fs);

resDir = fullfile(projectRoot, 'results');
if ~isfolder(resDir), mkdir(resDir); end

load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Ttest');
load(fullfile(projectRoot, 'models', 'trained_audio_nn.mat'), 'bestNet', 'mu', 'sg');

nTest = height(Ttest);
Ytest = Ttest.label;

%% 1. Pre-load normalized clean test waveforms (before filtering)
rawNormClips = cell(nTest, 1);
for i = 1:nTest
    xRaw = loadAudio(Ttest.filepath{i}, cfg);
    xRaw = xRaw(:) - mean(xRaw);
    rawNormClips{i} = xRaw / (max(abs(xRaw)) + eps);
end

% Verify addFading hits target SNR within 0.05 dB
rng(1);
[~, measSnr] = addFading(rawNormClips{1}, 1.0, 10, cfg.fs);
assert(abs(measSnr - 10) < 0.05, 'addFading SNR calibration mismatch!');

%% 2. Sweep Nakagami-m (m=1 is Rayleigh) across SNR levels & seeds
mValues   = [0.5, 1.0, 2.0];
mLabels   = {'Nakagami m = 0.5 (Severe)', 'Rayleigh (m = 1.0)', 'Nakagami m = 2.0 (Mild)'};
snrLevels = [20, 10, 5, 0];
seeds     = [11, 22, 33]; % Average over 3 random channel realizations

accMean = zeros(numel(mValues), numel(snrLevels));
accStd  = zeros(numel(mValues), numel(snrLevels));

fprintf('=== Phase 11 Fading Channel & Noise Robustness Sweep ===\n');
for mi = 1:numel(mValues)
    mVal = mValues(mi);
    fprintf('\nChannel: %s\n', mLabels{mi});

    for si = 1:numel(snrLevels)
        snrDb = snrLevels(si);
        seedAccs = zeros(numel(seeds), 1);

        for sd = 1:numel(seeds)
            rng(seeds(sd));
            Xnoisy = zeros(nTest, 69);

            for i = 1:nTest
                yChan   = addFading(rawNormClips{i}, mVal, snrDb, cfg.fs);
                xRx     = preprocess(yChan, cfg.fs, 'bp', filters);
                Xnoisy(i, :) = extractFeatures(xRx, cfg.fs, cfg, 'acf');
            end

            XnoisyNorm   = (Xnoisy - mu) ./ sg;
            Ypred        = vec2ind(bestNet(XnoisyNorm'))';
            seedAccs(sd) = mean(Ypred == Ytest) * 100;
        end

        accMean(mi, si) = mean(seedAccs);
        accStd(mi, si)  = std(seedAccs);
        fprintf('  SNR = %2d dB | Accuracy: %6.2f%% (+/- %.2f%%)\n', ...
            snrDb, accMean(mi, si), accStd(mi, si));
    end
end

%% 3. Save Results Table & Accuracy vs. SNR Plot
snrTable = array2table(accMean, 'RowNames', mLabels, ...
    'VariableNames', {'SNR_20dB', 'SNR_10dB', 'SNR_5dB', 'SNR_0dB'});
writetable(snrTable, fullfile(resDir, 'phase11_snr_table.csv'), 'WriteRowNames', true);

fig = figure('Name', 'Phase 11: Accuracy vs SNR Under Fading Channels', 'Position', [100 100 880 460]);
hold on;
markers = {'o-', 's-', '^-'};
for mi = 1:numel(mValues)
    errorbar(snrLevels, accMean(mi, :), accStd(mi, :), markers{mi}, ...
        'LineWidth', 1.8, 'MarkerSize', 7, 'DisplayName', mLabels{mi});
end
yline(91.69, 'k--', 'Clean Test Baseline (91.69%)', 'LineWidth', 1.3, 'DisplayName', 'Clean Baseline');
yline(33.33, 'r:', 'Random Chance (33.33%)', 'LineWidth', 1.2, 'DisplayName', 'Chance Level');
set(gca, 'XDir', 'reverse'); % 20 dB on left -> 0 dB degradation on right
xlabel('Signal-to-Noise Ratio, SNR (dB)');
ylabel('Test Classification Accuracy (%)');
title('Classifier Robustness Across Rayleigh and Nakagami-m Fading Channels');
ylim([25 100]); xlim([-1 21]);
legend('Location', 'SouthWest');
grid on;

saveas(fig, fullfile(resDir, 'phase11_channel_robustness.png'));
fprintf('\nPhase 11 complete! Saved SNR plot and CSV table to results/.\n');