%MAIN 多点标定：用 training_data 优化 Q7，结果保存为 optimize.csv
%
% 运行：MATLAB 中 cd 到本目录，命令行输入 main
%
% 输入（同目录）：
%   Q7.csv                    192 行 × 19 列，初始分段参数（GBK 表头）
%   training_data_*.csv       force + ADC(0,0)..ADC(15,11)，自动取最新一份
% 输出（同目录）：
%   optimize.csv              优化后的 192 组参数，格式兼容 Q7.csv
%
% 模型：每电极四段 Hinge，8 参数 [b=0, s1..s4, k1..k3]；
%       段斜率 s1..s4 递增（凸/饱和物理），拐点有序且间距 >= 25。
% 优化：多起点 + Adam(warmup/冻结拐点/早停) + 投影 + 验证选优 + 测试集评估。
% 依赖：仅基础 MATLAB。
clc;clear;close all;
%% ============ 配置 ============
cfg = default_config();

here = fileparts(mfilename('fullpath'));
f_q7 = fullfile(here, 'Q7.csv');

tr_list = dir(fullfile(here, 'training_data_*.csv'));
if isempty(tr_list)
    error('clean 目录下找不到 training_data_*.csv');
end
[~, ix] = max([tr_list.datenum]);          % 有多份时取最新
f_tr = fullfile(here, tr_list(ix).name);

fprintf('========== 用训练数据优化 Q7 ==========\n');
fprintf('初始参数: %s\n', f_q7);
fprintf('训练数据: %s\n', f_tr);
fprintf('凸性约束: %s\n\n', ternary(cfg.enforce_convex, '开启（s 递增）', '关闭（仅 s>0）'));

%% ============ 1. 读数据 ============
params0 = load_initial_params(f_q7, cfg);        % [192, 8]
[X, F]   = load_training_data(f_tr, cfg);        % [N帧,192], [N,1]
fprintf('初始参数: %d × 8 ; 训练样本: %d 帧\n', size(params0,1), size(F,1));

%% ============ 2. 切分数据（固定种子）============
rng(cfg.seed);
n = numel(F);
idx = randperm(n);  % 
n_test = max(2, round(n * cfg.test_ratio));  
n_val  = max(2, round(n * cfg.val_ratio));
te = idx(1:n_test);
va = idx(n_test+1 : n_test+n_val);
tr = idx(n_test+n_val+1 : end);
% randperm 返回行向量；若直接用它索引，y(tr) 会是行向量，
% 与 pred([n,1]) 做减法会隐式扩展成 [n×n]，导致后续梯度维度错乱。统一转列。
te = te(:);  va = va(:);  tr = tr(:);
fprintf('划分: train=%d, val=%d, test=%d\n', numel(tr), numel(va), numel(te));

%% ============ 3. 空间先验（只用训练集估基线）============
baseline = my_prctile(X(tr,:), 10, 1);           % 用训练集每通道 ADC 的 10% 分位数，估出每个通道的"零力基线"（空载时的 ADC 读数）
[center_all, support_all, valid_all] = estimate_spatial_targets(X, cfg, baseline);
fprintf('位置先验有效帧比例: %.1f%%\n\n', 100*mean(valid_all));

%% ============ 4. 公共量：样本权重 / 力尺度 / 邻接边 ============
weights = histogram_weights(F(tr));                     % 样本加权
force_scale = max(my_prctile(abs(F(tr)), 75, 1), 1.0);  %力尺度归一化因子
[edge_i, edge_j] = build_grid_edges(cfg);        % 四邻接，16×12 得 356 条无向边
coords = build_coords(cfg);                      % [192,2] 归一化坐标

%% ============ 5. 多起点优化 ============
starts = make_start_points(params0, cfg);        % {1×n_starts}, 每个 [192,8]
best = struct('params', [], 'val_mse', inf, 'start', 0);

for s = 1:cfg.n_starts
    p0 = starts{s};
    fprintf('--- 起点 %d/%d ---\n', s, cfg.n_starts);
    [p_best, val_mse, stats] = train_one( ...
        X(tr,:), F(tr), X(va,:), F(va), ...
        center_all(tr,:), support_all(tr,:), valid_all(tr), ...
        p0, params0, cfg, weights, force_scale, edge_i, edge_j, coords);
    fprintf('    验证 RMSE = %.5f N  (迭代 %d 次)\n', sqrt(max(val_mse,0)), stats.n_iter);
    if val_mse < best.val_mse
        best.params  = p_best;
        best.val_mse = val_mse;
        best.start   = s;
        fprintf('    >>> 刷新最优起点 = %d\n', s);
    end
end

%% ============ 6. 独立测试集评估 ============
ev = evaluate_model(best.params, X(te,:), F(te), ...
                    center_all(te,:), support_all(te,:), valid_all(te), coords, cfg);
fprintf('\n========== 结果 ==========\n');
fprintf('最优起点: %d, 验证 RMSE = %.5f N\n', best.start, sqrt(max(best.val_mse,0)));
fprintf('[独立测试集] R2=%.5f, MAE=%.4f N, RMSE=%.4f N, MAPE=%.3f%%, MaxErr=%.4f N\n', ...
        ev.R2, ev.MAE, ev.RMSE, ev.MAPE, ev.MaxError);
fprintf('             重心偏差=%.3f 格, 区域外力占比=%.3f\n', ...
        ev.center_error_cells, ev.outside_force_ratio);

k = best.params(:,6:8);
fprintf('拐点最小间距 = %.2f ADC (约束 >= %d)\n', min(diff(k,[],2)), cfg.gap);
if cfg.enforce_convex
    dv = diff(best.params(:,2:5), 1, 2);
    fprintf('段斜率增量最小 = %.3g (凸性满足: %s)\n', min(dv(:)), ...
            ternary(all(dv(:) >= 0), '是', '否'));
end

%% ============ 7. 保存 optimize.csv ============
f_out = fullfile(here, 'optimize.csv');
save_params_q7(f_out, best.params, cfg);
fprintf('参数已保存: %s\n', f_out);
