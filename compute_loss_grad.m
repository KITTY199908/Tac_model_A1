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
