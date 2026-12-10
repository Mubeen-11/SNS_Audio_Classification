function [bestNet, bestInfo, resultsTable] = trainNN(XtrainNorm, Ytrain, XvalNorm, Yval, hiddenCandidates)
% trainNN Trains candidate MLP classifiers using explicit train/val indices
% and selects the best model based on validation accuracy.
%
% Inputs:
%   XtrainNorm       - [nTrain x 69] Z-score normalized training features
%   Ytrain           - [nTrain x 1] training labels (1 = Speech, 2 = Music, 3 = Noise)
%   XvalNorm         - [nVal x 69] Z-score normalized validation features
%   Yval             - [nVal x 1] validation labels
%   hiddenCandidates - Cell array of hidden layer architectures (default: {[16], [32 16], [64 32]})
%
% Outputs:
%   bestNet          - Trained MATLAB patternnet object with highest validation accuracy
%   bestInfo         - Struct containing .architecture, .trainRecord, .trainAcc, .valAcc
%   resultsTable     - Summary table comparing all candidate architectures

    if nargin < 5 || isempty(hiddenCandidates)
        hiddenCandidates = {[16], [32 16], [64 32]};
    end

    rng(42); % Reproducible weight initialization

    % Combine Train + Val into column-major matrices [69 x N] for patternnet
    Xall = [XtrainNorm; XvalNorm]';
    Yall = [Ytrain; Yval]';

    nTr = size(XtrainNorm, 1);
    nVa = size(XvalNorm, 1);

    % One-hot target matrix [3 x N]
    Tall = zeros(3, nTr + nVa);
    for c = 1:3
        Tall(c, Yall == c) = 1;
    end

    bestValAcc = -inf;
    bestNet    = [];
    bestInfo   = struct();

    archNames = cell(numel(hiddenCandidates), 1);
    trainAccs = zeros(numel(hiddenCandidates), 1);
    valAccs   = zeros(numel(hiddenCandidates), 1);

    for i = 1:numel(hiddenCandidates)
        hSize = hiddenCandidates{i};
        archStr = mat2str(hSize);
        archNames{i} = archStr;

        net = patternnet(hSize, 'trainscg');
        net.performFcn = 'crossentropy';

        % Disable internal preprocessing (data is already Z-scored)
        net.inputs{1}.processFcns  = {};
        net.outputs{2}.processFcns = {};

        % Enforce explicit Train / Val split (no test split inside train)
        net.divideFcn = 'divideind';
        net.divideParam.trainInd = 1:nTr;
        net.divideParam.valInd   = (nTr + 1):(nTr + nVa);
        net.divideParam.testInd  = [];

        net.trainParam.epochs          = 300;
        net.trainParam.max_fail        = 15; % Early stopping patience
        net.trainParam.showWindow      = false;
        net.trainParam.showCommandLine = false;

        [net, tr] = train(net, Xall, Tall);

        % Compute Train and Validation accuracies
        predTr = vec2ind(net(XtrainNorm'));
        predVa = vec2ind(net(XvalNorm'));

        trAcc = mean(predTr(:) == Ytrain(:)) * 100;
        vaAcc = mean(predVa(:) == Yval(:))   * 100;

        trainAccs(i) = trAcc;
        valAccs(i)   = vaAcc;

        fprintf('Architecture %-10s | Train Acc: %6.2f%% | Val Acc: %6.2f%% (Best Epoch: %d)\n', ...
            archStr, trAcc, vaAcc, tr.best_epoch);

        if vaAcc > bestValAcc
            bestValAcc = vaAcc;
            bestNet    = net;
            bestInfo.architecture = archStr;
            bestInfo.trainRecord  = tr;
            bestInfo.trainAcc     = trAcc;
            bestInfo.valAcc       = vaAcc;
        end
    end

    resultsTable = table(archNames, trainAccs, valAccs, ...
        'VariableNames', {'Architecture', 'TrainAccPct', 'ValAccPct'});
end