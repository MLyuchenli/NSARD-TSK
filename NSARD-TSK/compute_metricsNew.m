function [recalls, precisions, f_scores, macro_averaged, micro_averaged, AvACC, CBA, mGM, CEN] = compute_metricsNew(y_true, conf_matrix)
% Compute multi-class metrics from a confusion matrix.
% y_true      : N×1 true labels
% conf_matrix : C×C confusion matrix (rows = true, cols = predicted)

    % Number of classes inferred from confusion matrix
    n_classes = size(conf_matrix, 1);

    recalls    = zeros(1, n_classes);
    precisions = zeros(1, n_classes);
    f_scores   = zeros(1, n_classes);

    % Global counts for micro-averaging
    total_tp = 0;
    total_fp = 0;
    total_fn = 0;
    total_tn = 0;

    % Per-class metrics
    for class_idx = 1:n_classes
        TP = conf_matrix(class_idx, class_idx);
        FP = sum(conf_matrix(:, class_idx)) - TP;
        FN = sum(conf_matrix(class_idx, :)) - TP;
        TN = sum(conf_matrix(:)) - TP - FP - FN;

        % Precision
        denom_p = TP + FP;
        if denom_p > 0
            precision = TP / denom_p;
        else
            precision = 0;
        end

        % Recall
        denom_r = TP + FN;
        if denom_r > 0
            recall = TP / denom_r;
        else
            recall = 0;
        end

        % F-score
        if (precision + recall) > 0
            f_score = 2 * (precision * recall) / (precision + recall);
        else
            f_score = 0;
        end

        precisions(class_idx) = precision;
        recalls(class_idx)    = recall;
        f_scores(class_idx)   = f_score;

        total_tp = total_tp + TP;
        total_fp = total_fp + FP;
        total_fn = total_fn + FN;
        total_tn = total_tn + TN;
    end

    % Macro-averaged metrics
    macro_averaged.precision = mean(precisions);
    macro_averaged.recall    = mean(recalls);
    macro_averaged.f_score   = mean(f_scores);

    % Micro-averaged metrics
    denom_micro_p = total_tp + total_fp;
    denom_micro_r = total_tp + total_fn;

    if denom_micro_p > 0
        micro_averaged.precision = total_tp / denom_micro_p;
    else
        micro_averaged.precision = 0;
    end

    if denom_micro_r > 0
        micro_averaged.recall = total_tp / denom_micro_r;
    else
        micro_averaged.recall = 0;
    end

    if (micro_averaged.precision + micro_averaged.recall) > 0
        micro_averaged.f_score = 2 * (micro_averaged.precision * micro_averaged.recall) / ...
                                    (micro_averaged.precision + micro_averaged.recall);
    else
        micro_averaged.f_score = 0;
    end

    % Average Accuracy (AvACC): average of per-class accuracies
    AvACC = 0;
    for class_idx = 1:n_classes
        row_sum = sum(conf_matrix(class_idx, :));  % true class support
        if row_sum > 0
            AvACC = AvACC + conf_matrix(class_idx, class_idx) / row_sum;
        end
    end
    AvACC = AvACC / n_classes;

    % Class Balance Accuracy (CBA)
    % For each class, accuracy normalized by max(row_sum, col_sum)
    CBA = 0;
    for class_idx = 1:n_classes
        row_sum = sum(conf_matrix(class_idx, :));
        col_sum = sum(conf_matrix(:, class_idx));
        denom   = max(row_sum, col_sum);
        if denom > 0
            CBA = CBA + (conf_matrix(class_idx, class_idx) / denom);
        end
    end
    CBA = CBA / n_classes;

    % Multiclass G-measure (mGM) – geometric mean of per-class recalls
    mGM = geomean(recalls);

    % Confusion Entropy (CEN)
    total_samples = sum(conf_matrix(:));
    CEN = 0;

    if total_samples == 0
        return;  % all zeros, keep CEN = 0
    end

    % P_j for each class
    P = zeros(1, n_classes);
    for j = 1:n_classes
        P(j) = (sum(conf_matrix(j, :)) + sum(conf_matrix(:, j))) / (2 * total_samples);
    end

    % CEN contribution from each class j
    for class_idx = 1:n_classes
        CEN_j = 0;

        row_sum_j = sum(conf_matrix(class_idx, :));
        col_sum_j = sum(conf_matrix(:, class_idx));
        denom_j   = row_sum_j + col_sum_j;

        if denom_j == 0
            continue;  % no mass for this class
        end

        for k = 1:n_classes
            if class_idx ~= k
                P_jk_j = conf_matrix(class_idx, k) / denom_j;
                P_kj_j = conf_matrix(k, class_idx) / denom_j;

                if P_jk_j > 0
                    CEN_j = CEN_j + P_jk_j * log(P_jk_j) / log(2 * n_classes);
                end
                if P_kj_j > 0
                    CEN_j = CEN_j + P_kj_j * log(P_kj_j) / log(2 * n_classes);
                end
            end
        end

        CEN_j = -CEN_j;
        CEN   = CEN + P(class_idx) * CEN_j;
    end
end
