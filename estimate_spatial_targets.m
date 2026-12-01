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
