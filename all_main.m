%ALL_MAIN 多点标定（单文件版）：主流程 + 全部子函数写在同一文件里。
%
% 运行：MATLAB 中 cd 到本目录，命令行输入 all_main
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
% 依赖：仅基础 MATLAB（R2016b 及以上，脚本内支持局部函数）。
%
% 说明：本文件与 main.m + 各 *.m 子函数完全等价，只是合并成一个文件，
%       不依赖其他 .m 文件。原文件保持不动。
clc; clearvars; close all;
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


% =====================================================================
%                         以下为本文件私有函数
% =====================================================================

function cfg = default_config()
%DEFAULT_CONFIG 默认配置。改这里即可调优化参数。
    cfg = struct();
    cfg.rows = 16;
    cfg.cols = 12;
    cfg.n_ch = cfg.rows * cfg.cols;      % 192
    cfg.Kmax = 4095;                     % 12bit ADC 上限
    cfg.gap  = 25;                       % 拐点最小间距
    cfg.epochs = 3000;                   % 单起点最大迭代
    cfg.lr = 0.03;
    cfg.n_starts = 10;                   % 多起点数
    cfg.reg = 1e-6;                      % 初始值锚定正则
    cfg.lambda_spatial = 0.01;           % 邻域平滑权重
    cfg.lambda_center  = 0.05;           % 力重心对齐权重
    cfg.lambda_outside = 0.02;           % 区域外惩罚权重
    cfg.warmup_ratio  = 0.10;            % 学习率预热比例
    cfg.freeze_ratio  = 0.30;            % 前 30% 冻结拐点
    cfg.patience = 5;                    % 验证集连续不改善 -> 早停
    cfg.seed = 42;
    cfg.enforce_convex = true;           % true=保证 s1<=s2<=s3<=s4（饱和物理）
                                         % false=只保证 s>0，等同 Python 原行为
    cfg.val_ratio  = 0.15;
    cfg.test_ratio = 0.15;
end

function P = load_initial_params(file, cfg)
    fid = fopen(file, 'r');
    if fid < 0, error('打不开文件: %s', file); end
    fgetl(fid);                                    % 跳过表头（GBK 中文，直接跳过）
    fmt = repmat('%f', 1, 19);
    C = textscan(fid, fmt, 'Delimiter', ',');
    fclose(fid);
    raw = [C{:}];
    if size(raw,1) ~= cfg.n_ch
        error('Q7.csv 通道数 %d 与配置 %d 不符', size(raw,1), cfg.n_ch);
    end
    s = [raw(:,7), raw(:,10), raw(:,13), raw(:,16)];
    k = [raw(:,2), raw(:,3), raw(:,4)];
    s = max(s, 1e-6);            %斜率下限截断，防止 0 或负斜率。
    s = project_slopes(s, cfg);                    % ★ 按凸性开关投影
    k = project_knots(k, cfg);
    P = [zeros(cfg.n_ch,1), s, k];                 % [b=0, s1..s4, k1..k3]
end

function [X, y] = load_training_data(file, cfg)
    fid = fopen(file, 'r', 'n', 'UTF-8');
    if fid < 0, error('打不开文件: %s', file); end
    fgetl(fid);                                    % 跳过表头（含 "ADC(r,c)" 引号逗号）
    fmt = ['%f', repmat('%f', 1, cfg.n_ch)];
    C = textscan(fid, fmt, 'Delimiter', ',');
    fclose(fid);
    D = [C{:}];
    y = D(:,1);
    X = D(:,2:end);
    bad = ~isfinite(y) | any(~isfinite(X), 2);
    X = X(~bad,:); y = y(~bad);
end

function [center, support, valid] = estimate_spatial_targets(X, cfg, baseline)
% 从 ADC 数据自动估出"每帧的力应该出现在哪些通道、重心在哪"。输出三个 N 维先验
% 
% 阈值去噪后得到 W（哪些电极真在受力）、把活动区膨胀一格得到 support（力可能出现的区域，给 outside_loss 用）、
% 用 W 对归一化坐标加权平均得到 center（力的重心，给 center_loss 用）；
% 顺带输出 valid（总响应太小的空帧不参与位置监督）。

    [N, ~] = size(X);
    act = max(X - baseline, 0); %去基线，逐元素取max( 负的变 0，正的保留 )
    smax = max(act, [], 2);     %每帧最大值输出
    thr  = max(6, 0.05 * smax); % 1 LSB ≈ 0.8 mV，6 ADC ≈ 5 mV  绝对下限（ADC单位），噪声底板
    active = act >= thr;
    act = act .* active;    % 逐元素点乘（强行置0）

    %即使某通道 act = 0（未达标），只要它的 X 比拐点高，F 就可能非 0。模型预测的力不会严格限制在实测激活区内，边缘通道会分到一点力。
    A = permute(reshape(act, [N, cfg.cols, cfg.rows]), [1, 3, 2]);
    S = A;
    for dr = -1:1
        for dc = -1:1
            if dr==0 && dc==0, continue; end
            % 源窗口（按平移方向裁剪）
            sr0 = max(1, 1-dr); sr1 = cfg.rows - max(0, dr);
            sc0 = max(1, 1-dc); sc1 = cfg.cols - max(0, dc);
            % 目标窗口
            dr0 = max(1, 1+dr); dr1 = cfg.rows - max(0, -dr);
            dc0 = max(1, 1+dc); dc1 = cfg.cols - max(0, -dc);
            S(:, dr0:dr1, dc0:dc1) = S(:, dr0:dr1, dc0:dc1) | A(:, sr0:sr1, sc0:sc1);
        end
    end
    %support 是给 outside_loss 用的——它惩罚"预测力落在 support 外"。
    support = reshape(permute(S, [1, 3, 2]), [N, cfg.n_ch]);  % 机械扩散 、 定位误差 、 避免过严惩罚

    %  判断有效帧
    % 同 A，act 按行优先，reshape 需 permute 还原成 [N,rows,cols]
    W = permute(reshape(act, [N, cfg.cols, cfg.rows]), [1, 3, 2]);
    total = sum(sum(W, 2), 3);   % 帧总值峰值？
    valid = total > 10;
    safe = max(total, 1e-8);
    % cr/cc 必须与 W 的行列语义一致：cr(r,c)=行坐标/(rows-1)，cc(r,c)=列坐标/(cols-1)
    % 用 ndgrid 直接按 [rows,cols] 生成，再 reshape 成 [1,rows,cols] 便于广播
    [rr, cc] = ndgrid((0:cfg.rows-1)/(cfg.rows-1), (0:cfg.cols-1)/(cfg.cols-1));
    cr = reshape(rr, [1, cfg.rows, cfg.cols]);
    cc = reshape(cc, [1, cfg.rows, cfg.cols]);
    center = zeros(N, 2);
    center(:,1) = squeeze(sum(sum(W .* cr, 2), 3)) ./ safe;
    center(:,2) = squeeze(sum(sum(W .* cc, 2), 3)) ./ safe;
    center(~valid,:) = 0;
end

function w = histogram_weights(y)
    n = numel(y);
    nb = max(5, min(50, round(2*sqrt(n)))); %直方图定分箱数 样本越多，力值分布越细
    [~, edges] = histcounts(y, nb);    %等间距直方图边界
    ids = discretize(y, edges);
    ids = max(1, min(nb, ids));
    cnt = accumarray(ids(:), 1, [nb,1]);
    w = 1 ./ (cnt(ids) + 1);           %样本 权重 
    w = w / max(mean(w), 1e-8);
end

function [ei, ej] = build_grid_edges(cfg)
    ei = []; ej = [];
    for r = 1:cfg.rows
        for c = 1:cfg.cols
            id = (r-1)*cfg.cols + c;
            if r < cfg.rows, ei(end+1)=id; ej(end+1)=r*cfg.cols+c; end
            if c < cfg.cols, ei(end+1)=id; ej(end+1)=(r-1)*cfg.cols+c+1; end
        end
    end
    ei = ei(:); ej = ej(:);
end

function coords = build_coords(cfg)
%BUILD_COORDS 生成 192×2 归一化坐标表 [行/15, 列/11]，坐标范围 0~1。
%
% ★ 必须按行优先排列：训练数据列顺序是 ADC(0,0), ADC(0,1)...ADC(0,11),
%   ADC(1,0)...，即通道 k 对应电极 (r=floor(k/cols), c=mod(k,cols))。
%   原来的 rr(:)/cc(:) 是列优先展开，和 F*coords 的按列对应会错位。
%   这里改用 repelem/repmat 显式生成行优先序列，与 Python 版一致。

    rows_vec = repelem((0:cfg.rows-1)', cfg.cols);   % 每个行号重复 cols 次
    cols_vec = repmat((0:cfg.cols-1)', cfg.rows, 1); % 列号序列重复 rows 次
    coords = [rows_vec/(cfg.rows-1), cols_vec/(cfg.cols-1)];
end

function starts = make_start_points(params0, cfg)
    levels = [0.10 100; 0.20 200; 0.30 300; 0.40 400];  % 斜率相对幅度, 拐点绝对幅度(ADC)
    starts = cell(1, cfg.n_starts);
    starts{1} = params0;  % 原始参数保底
    rng(cfg.seed + 1);
    for s = 2:cfg.n_starts
        lvl = levels(min(floor((s-2)/5)+1, 4), :); %s= 1  &&2~6：±10%	±100 ADC  &&7~10：±20%	±200 ADC
        p = params0;
        p(:,2:5) = p(:,2:5) .* (1 + lvl(1)*(2*rand(cfg.n_ch,4)-1)); % 斜率扰动0.9-1.1； 
        p(:,6:8) = p(:,6:8) + lvl(2)*(2*rand(cfg.n_ch,3)-1);        % 拐点扰动-100~100；
        p(:,2:5) = project_slopes(max(p(:,2:5), 1e-6), cfg);        % 斜率扰动限制 凸形
        p(:,6:8) = project_knots(p(:,6:8), cfg);
        starts{s} = p;
    end
end

function [p_best, best_val, stats] = train_one( ...
        Xtr, ytr, Xva, yva, ctr, str_, vtr, p0, pref, cfg, ...
        weights, force_scale, ei, ej, coords)

    s = p0(:,2:5);  k = p0(:,6:8);
    ms = zeros(size(s)); vs = zeros(size(s));
    mk = zeros(size(k)); vk = zeros(size(k));
    b1 = 0.9; b2 = 0.999; eps_ = 1e-8;
    best_val = inf; p_best = p0; no_improve = 0;
    n_iter = 0;
    % 默认 3000 轮 → warm=300、unfreeze=900、eval_every=100（保证至少约 20 次验证）。
    warm = max(1, round(cfg.epochs * cfg.warmup_ratio));
    unfreeze = round(cfg.epochs * cfg.freeze_ratio);
    eval_every = max(1, min(100, floor(cfg.epochs/20)));

    for ep = 1:cfg.epochs
        t = ep;
        [L, gs, gk] = compute_loss_grad(Xtr, ytr, s, k, ctr, str_, vtr, ...
                        weights, ei, ej, pref(:,2:5), pref(:,6:8), ...
                        cfg, force_scale, cfg.reg * reg_decay(ep, cfg), coords);
        if ~isfinite(L), error('Loss 出现 NaN/Inf（起点训练）'); end

        % ---- Adam（拐点解冻前梯度置零）----
        lr = cfg.lr * min(1, t/warm);
        if t < unfreeze, gk(:) = 0; end
        ms = b1*ms + (1-b1)*gs;   vs = b2*vs + (1-b2)*gs.^2;
        mk = b1*mk + (1-b1)*gk;   vk = b2*vk + (1-b2)*gk.^2;
        msh = ms/(1-b1^t);  vsh = vs/(1-b2^t);
        mkh = mk/(1-b1^t);  vkh = vk/(1-b2^t);
        step = lr * ternary(t >= unfreeze, 0.3, 1.0);
        s = s - step * msh ./ (sqrt(vsh) + eps_);
        if t >= unfreeze
            k = k - step * mkh ./ (sqrt(vkh) + eps_);
        end
        s = project_slopes(s, cfg);
        k = project_knots(k, cfg);
        n_iter = ep;

        % ---- 验证 + 早停 ----
        if mod(ep, eval_every) == 0 || ep == cfg.epochs
            vp = hinge_forward(Xva, s, k);
            val = mean((sum(vp,2) - yva).^2);
            if isfinite(val) && val < best_val
                best_val = val;
                p_best = [zeros(cfg.n_ch,1), s, k];
                no_improve = 0;
            else
                no_improve = no_improve + 1;
                if no_improve >= cfg.patience, break; end
            end
        end
    end
    stats.n_iter = n_iter;
end

function [loss, gs, gk, parts] = compute_loss_grad( ...
        X, y, s, k, center, support, valid, w, ei, ej, s0, k0, ...
        cfg, force_scale, reg_lambda, coords)

    [N, C] = size(X);
    R1 = max(X - k(:,1)', 0);
    R2 = max(X - k(:,2)', 0);
    R3 = max(X - k(:,3)', 0);
    F = hinge_forward(X, s, k);
    T = sum(F, 2) + 1e-8;
    pred = T - 1e-8;

    % --- 1. 合力 MSE ---
    res = pred - y;
    L_global = mean(res.^2 .* w);
    dF = 2 * res .* w / N;                       % [N,1]

    % --- 2. 力重心对齐 ---
    % dL_c/dF_ij = 2*fs²*valid/(V*T) * [δ·coords_j - δ·p_i]
    V = max(sum(valid), 1);
    vf = double(valid);
    pc = (F * coords) ./ T;                      % [N,2]
    delta = pc - center;
    L_center = force_scale^2 * sum(vf .* sum(delta.^2,2)) / V;
    delta_dot_pc = sum(delta .* pc, 2);          % [N,1]，不是 ||δ||²
    dF = dF + cfg.lambda_center * force_scale^2 * (vf/V) .* ...
         (2 * (delta*coords' - delta_dot_pc) ./ T);

    % --- 3. 区域外惩罚 ---
    out = sum(F .* (1-support), 2) ./ T;         % [N,1]
    L_out = force_scale^2 * sum(vf .* out.^2) / V;
    dF = dF + cfg.lambda_outside * force_scale^2 * (vf/V) .* ...
         (2*out) .* ((1-support) - out) ./ T;

    % --- 4. 邻域平滑（无量纲 q=[log s, k/Kmax]，Smooth-L1）---
    q = [log(s), k/cfg.Kmax];                    % [C,7]
    d = q(ei,:) - q(ej,:);
    ad = abs(d); beta = 0.1;
    sm = (ad<beta).*(d.^2/(2*beta)) + (ad>=beta).*(ad - 0.5*beta);
    L_spa = mean(sm(:));
    dsm = (ad<beta).*(d/beta) + (ad>=beta).*sign(d);
    E = numel(ei);
    % L_spa = mean(sm(:))，sm 共 E×7 个元素，故梯度要除 E*7（不是 E）
    gq = zeros(C,7);
    for e = 1:E
        gq(ei(e),:) = gq(ei(e),:) + dsm(e,:) / (E*7);
        gq(ej(e),:) = gq(ej(e),:) - dsm(e,:) / (E*7);
    end
    gs_spa = gq(:,1:4) ./ s;
    gk_spa = gq(:,5:7) / cfg.Kmax;

    % --- 5. 初始值锚定 ---
    % 注意：Python 的 np.mean 是全局平均（标量），MATLAB 的 mean 对矩阵按列平均
    % 返回行向量。这里用 (:) 展平后求均值，保证 L_reg 是标量，否则 1×4 + 1×3 会报错。
    ls = log(s); ls0 = log(s0);
    L_reg = reg_lambda * (mean((ls(:)-ls0(:)).^2) + mean(((k(:)-k0(:))/cfg.Kmax).^2));
    gs_reg = reg_lambda * 2*(ls-ls0)./s / (C*4);
    gk_reg = reg_lambda * 2*(k-k0)/cfg.Kmax^2 / (C*3);

    % --- 链回 s,k ---
    I1 = double(X > k(:,1)');  I2 = double(X > k(:,2)');  I3 = double(X > k(:,3)');
    gs_data = [ sum(dF.*(X - R1),1)', ...
                sum(dF.*(R1 - R2),1)', ...
                sum(dF.*(R2 - R3),1)', ...
                sum(dF.*R3,1)' ];
    gk_data = [ sum(dF.*(-(s(:,2)'-s(:,1)').*I1),1)', ...
                sum(dF.*(-(s(:,3)'-s(:,2)').*I2),1)', ...
                sum(dF.*(-(s(:,4)'-s(:,3)').*I3),1)' ];

    gs = gs_data + cfg.lambda_spatial*gs_spa + gs_reg;
    gk = gk_data + cfg.lambda_spatial*gk_spa + gk_reg;
    loss = L_global + cfg.lambda_center*L_center + cfg.lambda_outside*L_out ...
           + cfg.lambda_spatial*L_spa + L_reg;
    parts = struct('global',L_global,'center',L_center,'outside',L_out, ...
                   'spatial',L_spa,'reg',L_reg);
end

function F = hinge_forward(X, s, k)
    F = s(:,1)' .* X ...
      + (s(:,2)' - s(:,1)') .* max(X - k(:,1)', 0) ...
      + (s(:,3)' - s(:,2)') .* max(X - k(:,2)', 0) ...
      + (s(:,4)' - s(:,3)') .* max(X - k(:,3)', 0);
    F = max(F, 0);
end

function ev = evaluate_model(P, X, y, center, support, valid, coords, cfg)
    F = hinge_forward(X, P(:,2:5), P(:,6:8));
    pred = sum(F,2);
    err = pred - y;
    ss = sum((y-mean(y)).^2);
    ev.R2  = 1 - sum(err.^2)/max(ss, 1e-12);
    ev.MAE = mean(abs(err));
    ev.RMSE = sqrt(mean(err.^2));
    ev.MAPE = mean(abs(err)./max(abs(y),1e-6))*100;
    ev.MaxError = max(abs(err));

    vf = valid;
    if any(vf)
        T = max(sum(F,2),1e-8);
        pc = (F*coords)./T;
        dr = (pc(:,1)-center(:,1)) * max(cfg.rows-1, 1);
        dc = (pc(:,2)-center(:,2)) * max(cfg.cols-1, 1);
        ev.center_error_cells = mean(sqrt(dr(vf).^2 + dc(vf).^2));
        out = sum(F.*(1-support),2)./T;
        ev.outside_force_ratio = mean(out(vf));
    else
        ev.center_error_cells = NaN;
        ev.outside_force_ratio = NaN;
    end
end

function save_params_q7(file, P, cfg)
    n = size(P,1);
    M = zeros(n, 19);
    M(:,2)  = P(:,6);   M(:,3)  = P(:,7);   M(:,4)  = P(:,8);   % k1,k2,k3 -> 压强点列
    M(:,7)  = P(:,2);   M(:,10) = P(:,3);   M(:,13) = P(:,4);   M(:,16) = P(:,5);
    M(:,8)  = 0;        M(:,11) = 0;        M(:,14) = 0;        M(:,17) = 0;
    fid = fopen(file, 'w', 'n', 'UTF-8');
    fprintf(fid, '0kPa,30kPa,100kPa,200kPa,300kPa,,斜率1,截距1,,斜率2,截距2,,斜率3,截距3,,斜率4,截距4,,threshold\n');
    for i = 1:n
        fprintf(fid, '0,%.6f,%.6f,%.6f,0,,%.8f,0,,%.8f,0,,%.8f,0,,%.8f,0,,\n', ...
                M(i,2), M(i,3), M(i,4), M(i,7), M(i,10), M(i,13), M(i,16));
    end
    fclose(fid);
end

function s = project_slopes(s, cfg)
% enforce_convex=true 时，强制 s1 ≤ s2 ≤ s3 ≤ s4（每列 ≥ 前一列 + 1e-8），并 s ≤ 10
% enforce_convex=false 时，只保证 s > 1e-6，再 s ≤ 10
% 前向抬升，只抬不降，s1 是锚点。
% [0.5, 0.8, 0.3, 0.9] → [0.5, 0.8, 0.8, 0.9]

    if cfg.enforce_convex
        for j = 2:4
            s(:,j) = max(s(:,j), s(:,j-1) + 1e-8);
        end
    else
        s = max(s, 1e-6);
    end
    s = min(s, 10);
end

function k = project_knots(k, cfg)
% 先 sort(k,2) 排序
% 强制 k1 ≥ 0、k2 ≥ k1+gap、 k2+gap≤k3 ≤ Kmax，再反向夹紧
% gap = 25（ADC 单位），保证拐点不重合

    k = sort(k, 2);
    k(:,1) = max(k(:,1), 0);
    k(:,2) = max(k(:,2), k(:,1) + cfg.gap);
    k(:,3) = max(k(:,3), k(:,2) + cfg.gap);
    k(:,3) = min(k(:,3), cfg.Kmax);
    k(:,2) = min(k(:,2), k(:,3) - cfg.gap);
    k(:,1) = min(k(:,1), k(:,2) - cfg.gap);
    k = max(k, 0);
end

function p = my_prctile(X, pct, dim)
    if nargin < 3, dim = 1; end
    s = sort(X, dim);
    n = size(X, dim);
    ix = max(1, min(n, round(pct/100*n)));
    if dim == 1
        p = s(ix,:);
    else
        p = s(:,ix);
    end
end

function f = reg_decay(ep, cfg)
    if ep/cfg.epochs > 0.3
        prog = min(1, max(0, (ep/cfg.epochs - 0.3)/0.7));
        f = 1 - 0.5*prog;
    else
        f = 1;
    end
end

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end
