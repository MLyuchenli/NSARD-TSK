function mainQHOTSKARDStacking()
% Demo driver for NSARD-TSK (Nested Stacking TSK fuzzy classifier by
% Additive-Rule-Decomposition and Antinoisy-Labeling based learning).
%
% Loads a dataset, optionally injects symmetric label noise into the TRAINING
% labels (eq. (16)), trains NSARD-TSK, and reports averaged testing metrics
% over several random holdouts. AUC is computed from softmax posteriors so it
% stays meaningful on imbalanced data (where the eq.(21) aggregator may zero an
% absent class's raw column).

    clear; close all; rng(1);

    % ----------------------- configuration -----------------------
    dataFile  = './data/HTRU_2.xls';
    noiseRate = 0.20;     % symmetric training-label noise (eq.16); 0 disables
    num_runs  = 3;        % paper uses 10 trials with grid-searched hyperparams
    numRules  = 20;       % K, fuzzy rules per zero-order TSK

    options.seed              = 1;
    options.order             = 2;        % L_q, quasi-order
    options.sigma             = 1.0;      % GMF width (paper)
    options.pi                = 1e-2;     % pi, ARD regularization scale
    options.learningRate      = 1e-2;     % eta (Adam)
    options.numEpochs         = 1500;     % T_max (Adam converges slower than plain GD)
    options.epsilon           = 0.7;      % clean-data proportion (quantile)
    options.minDifficultRatio = 0.2;      % stop ARD chain below 0.2*N difficult
    options.maxSub            = 3;        % Q, number of subclassifiers
    options.aggBeta           = 1e-3;     % ridge beta for the aggregator
    options.alpha             = 0.7;      % label transition rate, ANL last sub

    % ----------------------- load + preprocess -----------------------
    data   = readtable(dataFile);
    labels = data{:, end};
    tblX   = data(:, 1:end-1);

    numericMask = varfun(@isnumeric, tblX, 'OutputFormat', 'uniform');
    Xnum = table2array(tblX(:, numericMask));
    if ~isempty(Xnum)
        Xmin = min(Xnum,[],1); Xmax = max(Xnum,[],1);
        Xrange = Xmax - Xmin; Xrange(Xrange==0) = 1;
        Xnum = (Xnum - Xmin) ./ Xrange;
    end

    tblCat = tblX(:, ~numericMask);
    if width(tblCat) > 0
        Xcat = [];
        for j = 1:width(tblCat)
            cj = tblCat{:, j};
            if iscell(cj) || isstring(cj), cj = categorical(cj); end
            Xcat = [Xcat, dummyvar(cj)]; %#ok<AGROW>
        end
        X = [Xnum, Xcat];
    else
        X = Xnum;
    end

    [Y, ~]  = grp2idx(labels);
    classes = unique(Y);
    C       = numel(classes);

    % ----------------------- storage -----------------------
    recalls=zeros(num_runs,C); precisions=zeros(num_runs,C); f_scores=zeros(num_runs,C);
    auc_scores=zeros(num_runs,C); AvACC=zeros(num_runs,1); CBA=zeros(num_runs,1);
    mGM=zeros(num_runs,1); CEN=zeros(num_runs,1); conf_all=zeros(C,C,num_runs);

    % ----------------------- runs -----------------------
    for run = 1:num_runs
        fprintf('Run %d/%d...\n', run, num_runs);
        cv  = cvpartition(Y, 'HoldOut', 0.3);
        Xtr = X(training(cv),:); Ytr = Y(training(cv));
        Xte = X(test(cv),:);     Yte = Y(test(cv));

        if noiseRate > 0
            Ytr = injectSymmetricNoise(Ytr, noiseRate, classes);   % eq.(16)
        end

        model = fitStackingQHOTSK(Xtr, Ytr, numRules, options);
        [y_pred, scoreMat] = predictStackingQHOTSK(model, Xte);

        % softmax posteriors for robust AUC
        Z = scoreMat - max(scoreMat,[],2); post = exp(Z); post = post ./ sum(post,2);

        conf = confusionmat(Yte, y_pred, 'Order', classes);
        conf_all(:,:,run) = conf;
        [r,p,f,~,~,AvACC(run),CBA(run),mGM(run),CEN(run)] = compute_metricsNew(Yte, conf);
        recalls(run,:)=r; precisions(run,:)=p; f_scores(run,:)=f;

        for c = 1:C
            [~,~,~,auc] = perfcurve(Yte, post(:,c), classes(c));
            auc_scores(run,c) = auc;
        end
    end

    % ----------------------- report -----------------------
    output_metricsNew(recalls, precisions, f_scores, auc_scores, AvACC, CBA, mGM, CEN);
    fprintf('SUMMARY  dataset=%s  noise=%.0f%%  meanAUC=%.4f  meanCEN=%.4f\n', ...
            dataFile, 100*noiseRate, mean(auc_scores(:)), mean(CEN));

    try
        av_conf = mean(conf_all, 3);
        figure; heatmap(av_conf); xlabel('Predicted'); ylabel('True');
        title('Average Confusion Matrix');
    catch
        % headless / batch mode: skip plotting
    end
end
