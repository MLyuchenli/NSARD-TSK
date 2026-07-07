function model = fitQHOTSKANL(X, Y, numRules, options)
% FITQHOTSKANL  Antinoisy-Labeling based learning of the LAST QHO-TSK fuzzy
% subclassifier QHO-TSK_Q (paper Algorithm 2, eqs. (16)-(20)).
%
% Under the symmetric label-noise assumption (eq. (16)) with label transition
% rate alpha, the antinoisy-labeling squared loss (eqs. (17)-(18)) is minimized.
% That loss is equivalent to least-squares regression onto the smoothed soft
% labels
%       Ytilde = (1-alpha)*onehot(y) + alpha/(C-1)*(1 - onehot(y)),
% i.e. mass (1-alpha) on the observed class and alpha/(C-1) on each other class
% -- this is exactly the target that appears inside the gradient eq. (19).
%
% Consequents P_Q are trained by gradient descent (eq. (20)); prediction uses
% the full P_Q.
%
% options: seed, learningRate(eta), numEpochs(Tmax), order(L), sigma, classes,
%          alpha (label transition rate; paper grid-searches (0.5,1) step 0.05).

    if ~isfield(options,'seed'),         options.seed = 1;            end
    if ~isfield(options,'learningRate'), options.learningRate = 1e-2; end
    if ~isfield(options,'numEpochs'),    options.numEpochs = 1500;    end
    if ~isfield(options,'order'),        options.order = 2;           end
    if ~isfield(options,'sigma'),        options.sigma = 1.0;         end
    if ~isfield(options,'alpha'),        options.alpha = 0.5;         end

    rng(options.seed);

    [N, D] = size(X);
    Y = Y(:);
    if isfield(options,'classes') && ~isempty(options.classes)
        classes = options.classes(:);
    else
        classes = unique(Y);
    end
    C = numel(classes);
    K = numRules;
    L = options.order;
    alpha = options.alpha;
    if L > D
        error('Order L (%d) must be <= number of features D (%d).', L, D);
    end
    if alpha < 0 || alpha >= 1
        error('Label transition rate alpha must be in [0,1). Got %g.', alpha);
    end

    % one-hot observed labels over the full class list
    Yoh = zeros(N, C);
    for i = 1:C
        Yoh(Y == classes(i), i) = 1;
    end

    % symmetric-noise smoothed soft labels (target inside eq. (19))
    if C > 1
        Ytilde = (1 - alpha) * Yoh + (alpha / (C - 1)) * (1 - Yoh);
    else
        Ytilde = Yoh;     % degenerate single-class guard
    end

    % antecedents: same QHO construction as ARD (L+1 independent rule banks)
    baseC   = [0, 0.25, 0.5, 0.75, 1];
    centers = cell(L + 1, 1);
    for l = 0:L
        centers{l + 1} = baseC( randi(numel(baseC), K, D) );
    end
    sigma = options.sigma;
    if L > 0
        Drands = randperm(D, L);
    else
        Drands = [];
    end

    Phi  = buildQHOFeatures(X, centers, sigma, Drands);   % N x P, P = K*(L+1)
    Pdim = size(Phi, 2);

    % --- Antinoisy-labeling squared loss (eqs. (19)-(20)), optimized by ADAM -
    % NOTE: paper eq. (19) writes the gradient as 2*sum_i(...); we mean-normalize
    % by N (factor 2/N) so the learning rate stays on the same scale as the ARD
    % subclassifiers. Adam (not vanilla GD) is used for the same reason as in
    % fitQHOTSKARD -- the QHO feature blocks are scale-imbalanced and plain GD
    % underfits. A closed-form least-squares (LLM) optimum also exists:
    %     P = (Phi'*Phi + beta*I) \ (Phi'*Ytilde).
    eta  = options.learningRate;
    T    = options.numEpochs;
    Pmat = zeros(Pdim, C);
    mP = zeros(Pdim, C); vP = zeros(Pdim, C);
    b1 = 0.9; b2 = 0.999; adamEps = 1e-8;
    for t = 1:T
        grad = (2 / N) * (Phi' * (Phi*Pmat - Ytilde));   % eq. (19), mean form
        mP = b1*mP + (1-b1)*grad;  vP = b2*vP + (1-b2)*(grad.^2);
        Pmat = Pmat - eta * ((mP/(1-b1^t)) ./ (sqrt(vP/(1-b2^t)) + adamEps));  % eq. (20), Adam
    end

    % --- pack model; predict with the full consequent P_Q ------------------
    model.type           = 'ANL';
    model.centers        = centers;
    model.sigma          = sigma;
    model.Drands         = Drands;
    model.order          = L;
    model.numRules       = K;
    model.classes        = classes;
    model.alpha          = alpha;
    model.P              = Pmat;
    model.predictWeights = Pmat;
    model.options        = options;
end
