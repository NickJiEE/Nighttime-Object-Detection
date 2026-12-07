%DCP + Local A Implementation
clear;

hz = dir('Hazy/*.jpg');
gt = dir('GT/*.jpg');
N = numel(hz);
scale = 0.25;
[p, s, rt] = deal(zeros(N,1));

for i = 1:N
    I = im2double(imresize(imread(fullfile(hz(i).folder, hz(i).name)), scale));
    R = im2double(imresize(imread(fullfile(gt(i).folder, gt(i).name)), scale));
    tic; J = dcp_localA(I); rt(i) = toc*1000;
    p(i) = psnr(J, R);
    s(i) = ssim(J, R);
end

fprintf('E5: PSNR %.3f  SD %.3f  |  SSIM %.4f  SD %.4f  |  %.2f ms\n', mean(p), std(p), mean(s), std(s), mean(rt));

%%\ View one example (change k to see others)
k = 40;
I = im2double(imresize(imread(fullfile(hz(k).folder, hz(k).name)), scale));
R = im2double(imresize(imread(fullfile(gt(k).folder, gt(k).name)), scale));

% big figure window
figure('Position', [50 50 1400 1000]);

% 2x2 grid so each picture is bigger
montage({I, dcp_dehaze(I), dcp_localA(I), R}, 'Size', [2 2], 'BorderSize', 5, 'BackgroundColor', 'w');
title('Top: Hazy | DCP      Bottom: DCP + Local A | Baseline');

% save it for the slides
exportgraphics(gcf, sprintf('scene%d_localA.png', k), 'Resolution', 200);


% DCP function
function J = dcp_dehaze(I)
patch = 15;

% fine tune
omega = 0.9;
t0 = 0.1;
se = strel('square', patch);

% dark channel
dark = imerode(min(I, [], 3), se);

% top 0.1%
n = max(1, round(0.001 * numel(dark)));
[~, idx] = maxk(dark(:), n);
Ivec = reshape(I, [], 3);
[~, j] = max(sum(Ivec(idx, :), 2));

% atmospheric light
A = reshape(Ivec(idx(j), :), 1, 1, 3);

% transmission
t = 1 - omega * imerode(min(I ./ A, [], 3), se);
t = imguidedfilter(t, rgb2gray(I), 'NeighborhoodSize', [41 41],'DegreeOfSmoothing', 1e-3);

% recover
J = min(max((I - A) ./ max(t, t0) + A, 0), 1);
end


% DCP + Local A function
function J = dcp_localA(I)
patch = 15;

% fine tune
omega = 0.9;
t0 = 0.1;
win = 121;
se = strel('square', patch);

% dark channel
dark = imerode(min(I, [], 3), se);

% top 0.1%
n = max(1, round(0.001 * numel(dark)));
[~, idx] = maxk(dark(:), n);
Ivec = reshape(I, [], 3);
[~, j] = max(sum(Ivec(idx, :), 2));

% global atmospheric light
Aglob = reshape(Ivec(idx(j), :), 1, 1, 3);

% local atmospheric light (brightest nearby value per color)
A = imdilate(I, strel('square', win));

% smooth it so there are no blocky edges
A = imgaussfilt(A, win/4);

% don't let A get too dark in unlit areas
A = max(A, 0.5 * Aglob);

% mix local and global A to remove halos
A = 0.5 * A + 0.5 * Aglob;

% transmission
t = 1 - omega * imerode(min(I ./ A, [], 3), se);
t = imguidedfilter(t, rgb2gray(I), 'NeighborhoodSize', [41 41],'DegreeOfSmoothing', 1e-3);

% recover
J = min(max((I - A) ./ max(t, t0) + A, 0), 1);
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
