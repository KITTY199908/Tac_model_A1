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
