function stackingModel = fitStackingQHOTSK(X, Y, numRules, options)
% FITSTACKINGQHOTSK  Train NSARD-TSK (paper Algorithm 3).
%
% Structure:
%   * QHO-TSK_1 .. QHO-TSK_{Q-1} are trained by Additive-Rule-Decomposition
%     learning (fitQHOTSKARD). Each one splits its input into clean data (the
%     correctly-classified samples with the smallest residual, retaining the
%     proportion epsilon) and difficult data (the rest). Only the difficult
%     data are passed to the next subclassifier. The chain stops when the
%     remaining difficult set drops below minDifficultRatio*N or maxSub-1 ARD
%     subclassifiers have been built.
%   * The last subclassifier QHO-TSK_Q is trained by Antinoisy-Labeling
%     learning (fitQHOTSKANL) on the remaining (almost-noisy) difficult set.
%   * A one-step ridge linear aggregation (eq. (21)) over all Q subclassifiers
%     is then fitted, but only on the clean data acquired from subclassifiers
%     1..Q-1 (never the last one).
%
% options fields (stacking-level; base-level fields are passed through):
%   epsilon           proportion (quantile in (0,1]) of correctly-classified
%                     samples retained as clean (paper Remark 3)            (0.6)
%   minDifficultRatio stop the ARD chain when |difficult| < ratio*N         (0.2)
%   maxSub            maximum number of subclassifiers Q                    (3)
%   aggBeta           ridge parameter beta of the aggregator (eq. (21))     (1e-3)
%   alpha             label transition rate for the ANL last subclassifier  (0.5)

    if ~isfield(options,'seed'),              options.seed = 1;                end
    if ~isfield(options,'epsilon'),           options.epsilon = 0.6;           end
    if ~isfield(options,'minDifficultRatio'), options.minDifficultRatio = 0.2; end
    if ~isfield(options,'maxSub'),            options.maxSub = 3;              end
    if ~isfield(options,'aggBeta'),           options.aggBeta = 1e-3;          end
    if ~isfield(options,'alpha'),             options.alpha = 0.5;             end

    [N, ~]  = size(X);
    Y       = Y(:);
    classes = unique(Y);
    C       = numel(classes);

    baseOpts         = options;
    baseOpts.classes = classes;          % keep score columns aligned across depth

    Nstop     = ceil(options.minDifficultRatio * N);
    remaining = (1:N).';
    ardModels   = {};
    cleanIdxAll = {};

    % ---- ARD subclassifiers QHO-TSK_1 .. QHO-TSK_{Q-1} --------------------
    for q = 1:(options.maxSub - 1)
        if isempty(remaining) || numel(remaining) < Nstop
            break;
        end
        idx = remaining;
        bo  = baseOpts; bo.seed = options.seed + q;
        mdl = fitQHOTSKARD(X(idx,:), Y(idx), numRules, bo);

        [cleanLocal, diffLocal] = splitCleanDifficult( ...
            mdl, X(idx,:), Y(idx), options.epsilon, classes);

        ardModels{end+1}   = mdl;            %#ok<AGROW>
        cleanIdxAll{end+1} = idx(cleanLocal);%#ok<AGROW>
        remaining          = idx(diffLocal);
    end

    % ---- ANL last subclassifier QHO-TSK_Q on the remaining difficult set --
    if isempty(remaining)
        remaining = (1:N).';   % guard: nothing separated -> train on all data
    end
    bo = baseOpts; bo.seed = options.seed + options.maxSub; bo.alpha = options.alpha;
    anlModel = fitQHOTSKANL(X(remaining,:), Y(remaining), numRules, bo);

    baseModels = [ardModels, {anlModel}];
    Q          = numel(baseModels);

    % ---- ridge linear aggregation on clean data from q<Q (eq. (21)) -------
    if isempty(cleanIdxAll)
        cleanIdx = [];
    else
        cleanIdx = unique(vertcat(cleanIdxAll{:}));
    end

    if Q == 1 || isempty(cleanIdx)
        % no aggregation possible -> predict with the single last subclassifier
        stackingModel = buildStackModel(baseModels, [], Q, classes, options);
        return;
    end

    Xc   = X(cleanIdx,:);
    yc   = Y(cleanIdx);
    Nc   = numel(cleanIdx);
    rawC = zeros(Nc, Q, C);                 % class-c score of each base on clean data
    for j = 1:Q
        [~, sj] = predictQHOTSKARD(baseModels{j}, Xc);     % Nc x C
        rawC(:, j, :) = reshape(sj, [Nc, 1, C]);
    end

    W    = zeros(Q, C);
    beta = options.aggBeta;
    for c = 1:C
        Yc      = rawC(:, :, c);                   % Nc x Q
        tc      = double(yc == classes(c));        % Nc x 1
        W(:, c) = (Yc' * Yc + beta * eye(Q)) \ (Yc' * tc);   % eq. (21)
    end

    stackingModel = buildStackModel(baseModels, W, Q, classes, options);
end

% ========================================================================
function m = buildStackModel(baseModels, W, Q, classes, options)
    m.baseModels        = baseModels;
    m.aggregatorWeights = W;          % Q x C, or [] when no aggregation
    m.Q                 = Q;
    m.classes           = classes;
    m.options           = options;
end
