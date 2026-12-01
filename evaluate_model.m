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
