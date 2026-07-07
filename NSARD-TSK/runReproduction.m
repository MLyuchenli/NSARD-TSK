function results = runReproduction(datasets, noiseLevels, numTrials, options, numRules)
% RUNREPRODUCTION  Semi-reproduction harness: run NSARD-TSK across datasets and
% symmetric-noise levels and report mean +/- std test AUC (macro one-vs-rest,
% from softmax posteriors) and CEN. This runs OUR method only -- no baselines.
%
% Usage:
%   runReproduction                                   % HTRU, noise 0/10/20/30%
%   runReproduction({'./data/HTRU_2.xls'}, [0 .2])    % custom list / noise
%
% Hyperparameters here are fixed and reasonable; the paper grid-searches them
% (L, K, Q, eta, pi, alpha) per dataset, so absolute numbers may differ.

    if nargin < 1 || isempty(datasets),    datasets    = {'./data/HTRU_2.xls'}; end
    if nargin < 2 || isempty(noiseLevels), noiseLevels = [0 0.10 0.20 0.30];    end
    if nargin < 3 || isempty(numTrials),   numTrials   = 3;                     end
    if nargin < 4 || isempty(options)
        options = struct('order',2,'sigma',1.0,'pi',1e-2,'learningRate',5e-2, ...
                         'numEpochs',800,'epsilon',0.7,'minDifficultRatio',0.2, ...
                         'maxSub',3,'aggBeta',1e-3,'alpha',0.7);
    end
    if nargin < 5 || isempty(numRules),    numRules    = 20;                    end

    fprintf('%-26s %6s  %-18s %-18s\n', 'dataset', 'noise', 'AUC (mean+/-std)', 'CEN (mean+/-std)');
    fprintf('%s\n', repmat('-', 1, 72));
    results = struct('dataset',{},'noise',{},'aucMean',{},'aucStd',{},'cenMean',{},'cenStd',{});

    for di = 1:numel(datasets)
        [X, Y, classes] = loadDataset(datasets{di});
        C = numel(classes);
        [~, nm, ext] = fileparts(datasets{di});
        for ni = 1:numel(noiseLevels)
            nr   = noiseLevels(ni);
            aucs = zeros(numTrials,1);
            cens = zeros(numTrials,1);
            for t = 1:numTrials
                rng(100*t + ni);                         % reproducible per trial
                cv  = cvpartition(Y, 'HoldOut', 0.3);
                Xtr = X(training(cv),:); Ytr = Y(training(cv));
                Xte = X(test(cv),:);     Yte = Y(test(cv));
                if nr > 0, Ytr = injectSymmetricNoise(Ytr, nr, classes); end

                opt = options; opt.seed = t;
                model = fitStackingQHOTSK(Xtr, Ytr, numRules, opt);
                [yp, sc] = predictStackingQHOTSK(model, Xte);

                % align to the model's classes; use the label union for the
                % confusion order so a class seen only in the test split (rare
                % classes under a holdout) never throws.
                cl = model.classes; Cm = numel(cl);
                Z = sc - max(sc,[],2); post = exp(Z); post = post ./ sum(post,2);
                conf = confusionmat(Yte, yp, 'Order', union(cl, unique(Yte)));
                [~,~,~,~,~,~,~,~,cen] = compute_metricsNew(Yte, conf);
                ac = zeros(Cm,1);
                for c = 1:Cm, [~,~,~,ac(c)] = perfcurve(Yte, post(:,c), cl(c)); end
                aucs(t) = mean(ac);
                cens(t) = cen;
            end
            fprintf('%-26s %5.0f%%  %.4f +/- %.4f    %.4f +/- %.4f\n', ...
                    [nm ext], 100*nr, mean(aucs), std(aucs), mean(cens), std(cens));
            results(end+1) = struct('dataset',[nm ext], 'noise',nr, ...
                'aucMean',mean(aucs), 'aucStd',std(aucs), ...
                'cenMean',mean(cens), 'cenStd',std(cens)); %#ok<AGROW>
        end
    end
end

% ------------------------------------------------------------------------
function [X, Y, classes] = loadDataset(fpath)
% Same preprocessing as the demo: numeric features min-max normalized to [0,1],
% categorical features dummy-encoded, labels mapped to 1..C.
    data   = readtable(fpath);
    labels = data{:, end};
    tblX   = data(:, 1:end-1);

    numMask = varfun(@isnumeric, tblX, 'OutputFormat', 'uniform');
    Xnum = table2array(tblX(:, numMask));
    if ~isempty(Xnum)
        mn = min(Xnum,[],1); mx = max(Xnum,[],1); rg = mx - mn; rg(rg==0) = 1;
        Xnum = (Xnum - mn) ./ rg;
    end

    tblCat = tblX(:, ~numMask);
    Xcat = [];
    for j = 1:width(tblCat)
        cj = tblCat{:, j};
        if iscell(cj) || isstring(cj), cj = categorical(cj); end
        Xcat = [Xcat, dummyvar(cj)]; %#ok<AGROW>
    end

    X = [Xnum, Xcat];
    [Y, ~]  = grp2idx(labels);
    classes = unique(Y);
end
