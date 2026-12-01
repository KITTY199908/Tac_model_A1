function f = reg_decay(ep, cfg)
    if ep/cfg.epochs > 0.3
        prog = min(1, max(0, (ep/cfg.epochs - 0.3)/0.7));
        f = 1 - 0.5*prog;
    else
        f = 1;
    end
end
