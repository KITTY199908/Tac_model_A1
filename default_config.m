function cfg = default_config()
%DEFAULT_CONFIG 默认配置。改这里即可调优化参数，不用动 main.m。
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
