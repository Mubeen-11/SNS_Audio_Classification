% evalFilters.m
% Section 3 Experiment: Evaluates the pipeline across Band-Pass ('bp'),
% Low-Pass ('lp'), High-Pass ('hp'), and No Filter ('none'), comparing
% mean ZCR and test classification accuracy.

clear; clc; close all;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

cfg     = config();
filters = designFilters(cfg.fs);

resDir = fullfile(projectRoot, 'results');
if ~isfolder(resDir), mkdir(resDir); end

load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Ttrain', 'Tval', 'Ttest');
load(fullfile(projectRoot, 'models', 'trained_audio_nn.mat'), 'bestNet', 'mu', 'sg');

modes     = {'bp', 'lp', 'hp', 'none'};
modeNames = {'Band-Pass (80-7000 Hz)', 'Low-Pass (<3500 Hz)', ...
             'High-Pass (>300 Hz)', 'No Filter (Raw)'};

fixedModelAcc  = zeros(numel(modes), 1);
retrainedAcc   = zeros(numel(modes), 1);
meanZcrSpeech  = zeros(numel(modes), 1);
meanZcrMusic   = zeros(numel(modes), 1);
meanZcrNoise   = zeros(numel(modes), 1);

fprintf('=== Section 3 Experiment: Digital Filter Comparison Study ===\n');

for m = 1:numel(modes)
    mode = modes{m};
    fprintf('\n[%d/4] Evaluating mode: %s...\n', m, modeNames{m});

    % Extract test features under this filter mode
    [Xte_m, Yte_m] = buildFeatureDataset(Ttest, cfg, filters, false, mode, 'acf');

    % Record mean ZCR (column 5 of extractFeatures) per class
    meanZcrSpeech(m) = mean(Xte_m(Yte_m == 1, 5));
    meanZcrMusic(m)  = mean(Xte_m(Yte_m == 2, 5));
    meanZcrNoise(m)  = mean(Xte_m(Yte_m == 3, 5));

    % 1. Test with existing BP-trained model (shows domain shift if filter changes)
    XteNorm_m        = (Xte_m - mu) ./ sg;
    predFixed        = vec2ind(bestNet(XteNorm_m'))';
    fixedModelAcc(m) = mean(predFixed == Yte_m) * 100;

    % 2. Retrain [64 32] model specifically on this filter mode for fair comparison
    if strcmp(mode, 'bp')
        retrainedAcc(m) = fixedModelAcc(m);
    else
        [Xtr_m, Ytr_m] = buildFeatureDataset(Ttrain, cfg, filters, false, mode, 'acf');
        [Xva_m, Yva_m] = buildFeatureDataset(Tval,   cfg, filters, false, mode, 'acf');
        mu_m = mean(Xtr_m, 1); sg_m = std(Xtr_m, 0, 1); sg_m(sg_m < 1e-8) = 1;
        [net_m, ~, ~] = trainNN((Xtr_m - mu_m)./sg_m, Ytr_m, (Xva_m - mu_m)./sg_m, Yva_m, {[64 32]});
        predRetrain   = vec2ind(net_m(((Xte_m - mu_m)./sg_m)'))';
        retrainedAcc(m) = mean(predRetrain == Yte_m) * 100;
    end
end

filterTable = table(modeNames(:), meanZcrSpeech, meanZcrMusic, meanZcrNoise, ...
    fixedModelAcc, retrainedAcc, ...
    'VariableNames', {'FilterMode', 'ZCR_Speech', 'ZCR_Music', 'ZCR_Noise', ...
                      'FixedBPModelAccPct', 'RetrainedAccPct'});

disp(filterTable);
writetable(filterTable, fullfile(resDir, 'exp_filter_study.csv'));
fprintf('Saved Filter Study table to results/exp_filter_study.csv.\n');