function model = fitQHOTSKARD(X, Y, numRules, options)
% FITQHOTSKARD  Additive-Rule-Decomposition based learning of a QHO-TSK fuzzy
% subclassifier (paper Algorithm 1, used for every QHO-TSK_q with q < Q).
%
% The consequent matrix is additively decomposed as  P_q = U_q + V_q  (eq. (9)):
%   U_q : DESIRED part, regularized by lambda_U(t) = pi * t      (increasing).
%         Implemented as a proximal step anchored at the previous iterate,
%         which is equivalent to an effective learning rate eta/(1+2*eta*lambda_U)
%         -> U slows down and FREEZES in late iterations, so it memorizes the
%         clean data acquired in early training.
%   V_q : UNDESIRED part, regularized by lambda_V(t) = pi * e^{-t} (decreasing).
%         Ordinary L2 anchored at 0 -> V is pinned near 0 early and released
%         later to absorb noisy / hard patterns.
% Both U and V are updated every iteration from the same empirical gradient
% (paper eqs. (11)-(15)).
%
% PREDICTION USES THE DESIRED PART U_q ONLY; V_q is kept for inspection but
% discarded at inference time (paper, Section III-A).
%
% options fields (with paper-faithful defaults):
%   seed         random seed                                   (1)
%   learningRate eta                                           (1e-2)
%   numEpochs    T_max                                         (1500)
%   order        L_q, the quasi-order                          (2)
%   pi           pi, balances empirical loss vs regularization (1e-2)
%   sigma        Gaussian width of every GMF                   (1.0)
%   classes      full class list (so score columns stay aligned across the
%                nested stacking even when a subset misses a class)

    if ~isfield(options,'seed'),         options.seed = 1;            end
    if ~isfield(options,'learningRate'), options.learningRate = 1e-2; end
    if ~isfield(options,'numEpochs'),    options.numEpochs = 1500;    end
    if ~isfield(options,'order'),        options.order = 2;           end
    if ~isfield(options,'pi'),           options.pi = 1e-2;           end
    if ~isfield(options,'sigma'),        options.sigma = 1.0;         end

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
    if L > D
        error('Order L (%d) must be <= number of features D (%d).', L, D);
    end

    % one-hot targets over the full class list
    Yoh = zeros(N, C);
    for i = 1:C
        Yoh(Y == classes(i), i) = 1;
    end

    % --- antecedents: L+1 INDEPENDENT random rule banks --------------------
    % m_{k,d} randomly chosen from the 5 interpretable partitions; sigma fixed.
    baseC   = [0, 0.25, 0.5, 0.75, 1];
    centers = cell(L + 1, 1);
    for l = 0:L
        centers{l + 1} = baseC( randi(numel(baseC), K, D) );
    end
    sigma = options.sigma;

    % randomly-selected feature subset S_q for the higher-order products
    if L > 0
        Drands = randperm(D, L);
    else
        Drands = [];
    end

    % --- feature matrix Psi (eq. (6)); blocks normalized per eq. (3) --------
    Phi = buildQHOFeatures(X, centers, sigma, Drands);   % N x P, P = K*(L+1)
    P   = size(Phi, 2);

    % --- ARD optimization (eqs. (11)-(15)) ---------------------------------
    % Consequents are optimized with ADAM rather than vanilla gradient descent.
    % The QHO feature blocks differ in scale by orders of magnitude (the high-
    % order x-product blocks are ~1e-5), so a single-rate GD cannot train the
    % high-order blocks and underfits badly; Adam's per-parameter adaptive step
    % fixes this and reaches the least-squares ceiling. The ARD dynamics are
    % preserved: U uses a proximally-decaying learning rate (lambda_U(t)=pi*t)
    % so it freezes in late iterations, while V carries an L2 term
    % (lambda_V(t)=pi*e^{-t}) that suppresses it early and releases it late.
    eta = options.learningRate;
    pic = options.pi;
    T   = options.numEpochs;
    U  = zeros(P, C); V  = zeros(P, C);
    mU = zeros(P, C); vU = zeros(P, C);
    mV = zeros(P, C); vV = zeros(P, C);
    b1 = 0.9; b2 = 0.999; adamEps = 1e-8;

    for t = 1:T
        res     = Phi * (U + V) - Yoh;          % N x C residual at current (U,V)
        gradEmp = (2 / N) * (Phi' * res);       % P x C empirical gradient (shared)
        lamU = pic * t;                         % lambda_U(t) = pi * t
        lamV = pic * exp(-t);                   % lambda_V(t) = pi * e^{-t}

        % V: empirical gradient + L2 weight decay, Adam step.
        gV = gradEmp + 2 * lamV * V;
        mV = b1*mV + (1-b1)*gV;  vV = b2*vV + (1-b2)*(gV.^2);
        V  = V - eta * ((mV/(1-b1^t)) ./ (sqrt(vV/(1-b2^t)) + adamEps));

        % U: empirical gradient, Adam step, with proximally-decaying LR (freeze).
        mU = b1*mU + (1-b1)*gradEmp;  vU = b2*vU + (1-b2)*(gradEmp.^2);
        lrU = eta / (1 + 2 * eta * lamU);
        U   = U - lrU * ((mU/(1-b1^t)) ./ (sqrt(vU/(1-b2^t)) + adamEps));
    end

    % --- pack model; predict with the DESIRED part U -----------------------
    model.type           = 'ARD';
    model.centers        = centers;
    model.sigma          = sigma;
    model.Drands         = Drands;
    model.order          = L;
    model.numRules       = K;
    model.classes        = classes;
    model.U              = U;
    model.V              = V;
    model.predictWeights = U;          % q < Q uses U_q only
    model.options        = options;
end
