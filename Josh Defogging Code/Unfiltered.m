% Unfiltered Images against baselines
clear;

hz = dir('Hazy/*.jpg');  gt = dir('GT/*.jpg');
N = numel(hz);
scale = 0.25;
[p0, s0] = deal(zeros(N,1));

for i = 1:N
    I = im2double(imresize(imread(fullfile('Hazy', hz(i).name)), scale));
    R = im2double(imresize(imread(fullfile('GT',   gt(i).name)), scale));
    p0(i) = psnr(I, R);
    s0(i) = ssim(I, R);
end

fprintf('E0: PSNR %.3f  SD %.3f  |  SSIM %.4f  SD %.4f\n', mean(p0), std(p0), mean(s0), std(s0)); %[output:671019de]

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
%[output:671019de]
%   data: {"dataType":"text","outputData":{"text":"E0: PSNR 13.849  SD 2.721  |  SSIM 0.4484  SD 0.2025\n","truncated":false}}
%---
