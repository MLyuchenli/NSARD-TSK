% output_metricsNew.m
% Display evaluation metrics across multiple runs, including AvACC, CBA, mGM, CEN.

function output_metricsNew(recalls, precisions, f_scores, auc_scores, AvACC, CBA, mGM, CEN)

    % recalls / precisions / f_scores: [numRuns × numClasses]
    % auc_scores                  : [numRuns × numClasses]
    % AvACC, CBA, mGM, CEN        : [numRuns × 1]

    % Per-class metrics across runs
    avg_recall    = mean(recalls,    1);
    std_recall    = std(recalls, 0,  1);

    avg_precision = mean(precisions, 1);
    std_precision = std(precisions, 0, 1);

    avg_f_score   = mean(f_scores,   1);
    std_f_score   = std(f_scores, 0, 1);

    % AUC per class
    avg_auc       = mean(auc_scores, 1);
    std_auc       = std(auc_scores, 0, 1);

    % New metrics across runs
    avg_AvACC = mean(AvACC);
    std_AvACC = std(AvACC);

    avg_CBA   = mean(CBA);
    std_CBA   = std(CBA);

    avg_mGM   = mean(mGM);
    std_mGM   = std(mGM);

    avg_CEN   = mean(CEN);
    std_CEN   = std(CEN);

    % ===== Display =====
    fprintf('=== Performance over %d runs ===\n', size(recalls,1));

    fprintf('\nPer-class Recall (average ± std):\n');
    disp([avg_recall; std_recall]);

    fprintf('Per-class Precision (average ± std):\n');
    disp([avg_precision; std_precision]);

    fprintf('Per-class F-score (average ± std):\n');
    disp([avg_f_score; std_f_score]);

    fprintf('Per-class AUC (average ± std):\n');
    disp([avg_auc; std_auc]);

    % New metrics: AvACC, CBA, mGM, CEN
    fprintf('\nAverage Accuracy (AvACC) (average ± std):\n');
    disp([avg_AvACC, std_AvACC]);

    fprintf('Class Balance Accuracy (CBA) (average ± std):\n');
    disp([avg_CBA, std_CBA]);

    fprintf('Multiclass G-measure (mGM) (average ± std):\n');
    disp([avg_mGM, std_mGM]);

    fprintf('Confusion Entropy (CEN) (average ± std):\n');
    disp([avg_CEN, std_CEN]);

    % 可以视需要扩展为写入文件
end
