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
