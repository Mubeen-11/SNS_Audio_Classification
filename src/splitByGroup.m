function [Ttrain, Tval, Ttest] = splitByGroup(T)
% splitByGroup Splits manifest into Train, Validation, and Test sets by group
% (fold for UrbanSound8K, speaker ID for LibriSpeech) to prevent data leakage.
%
% Input:
%   T      - Manifest table returned by buildManifest()
%
% Outputs:
%   Ttrain - Training subset (~70%: Folds 1-7 + 70% of speakers)
%   Tval   - Validation subset (~20%: Folds 8-9 + 20% of speakers)
%   Ttest  - Test subset (~10%: Fold 10 + 10% of speakers)

    rng(42); % Reproducible speaker partition across all teammates

    %% 1. Split UrbanSound8K rows by predefined folds (Music & Noise)
    isUrban = startsWith(T.group, 'fold');
    Turban  = T(isUrban, :);

    trainFolds = {'fold1','fold2','fold3','fold4','fold5','fold6','fold7'};
    valFolds   = {'fold8','fold9'};
    testFolds  = {'fold10'};

    uTrain = Turban(ismember(Turban.group, trainFolds), :);
    uVal   = Turban(ismember(Turban.group, valFolds), :);
    uTest  = Turban(ismember(Turban.group, testFolds), :);

    %% 2. Split LibriSpeech rows by unique Speaker ID (70% / 20% / 10%)
    Tspeech  = T(~isUrban, :);
    speakers = unique(Tspeech.group);
    speakers = speakers(randperm(numel(speakers)));

    nSpk     = numel(speakers);
    nTrain   = round(0.70 * nSpk);
    nVal     = round(0.20 * nSpk);

    trainSpk = speakers(1:nTrain);
    valSpk   = speakers(nTrain+1 : nTrain+nVal);
    testSpk  = speakers(nTrain+nVal+1 : end);

    sTrain = Tspeech(ismember(Tspeech.group, trainSpk), :);
    sVal   = Tspeech(ismember(Tspeech.group, valSpk), :);
    sTest  = Tspeech(ismember(Tspeech.group, testSpk), :);

    %% 3. Combine, Shuffle & Verify Zero Group Overlap
    Ttrain = [sTrain; uTrain];
    Tval   = [sVal;   uVal];
    Ttest  = [sTest;  uTest];

    Ttrain = Ttrain(randperm(height(Ttrain)), :);
    Tval   = Tval(randperm(height(Tval)), :);
    Ttest  = Ttest(randperm(height(Ttest)), :);

    assert(isempty(intersect(Ttrain.group, Tval.group)),  'Leakage: Train/Val share groups!');
    assert(isempty(intersect(Ttrain.group, Ttest.group)), 'Leakage: Train/Test share groups!');
    assert(isempty(intersect(Tval.group,   Ttest.group)), 'Leakage: Val/Test share groups!');
end