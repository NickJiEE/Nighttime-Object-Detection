%Pretrained DehazeNet implementation
% Uses the authors' pretrained weights (dehaze.mat), no training
clear;

hz = dir('Hazy/*.jpg'); 
gt = dir('GT/*.jpg');
N = numel(hz); 
scale = 0.25;
[p, s, rt] = deal(zeros(N,1));

for i = 1:N
    I = im2double(imresize(imread(fullfile(hz(i).folder, hz(i).name)), scale));
    R = im2double(imresize(imread(fullfile(gt(i).folder, gt(i).name)), scale));

    % run DehazeNet and time it
    tic; J = run_cnn(I); rt(i) = toc*1000;

    % remove invalid pixels and clip to [0,1]
    J(~isfinite(J)) = 0;
    J = min(max(J, 0), 1);

    p(i) = psnr(J, R);
    s(i) = ssim(J, R);
    fprintf('%2d/%d  %.2f dB\n', i, N, p(i));
end

fprintf('E4: PSNR %.3f  SD %.3f  |  SSIM %.4f  SD %.4f  |  %.2f ms\n', ...
    mean(p), std(p), mean(s), std(s), mean(rt));

%% View one example (change k to see others)
k = 40;
I = im2double(imresize(imread(fullfile(hz(k).folder, hz(k).name)), scale));
R = im2double(imresize(imread(fullfile(gt(k).folder, gt(k).name)), scale));
figure; montage({I, min(max(run_cnn(I), 0), 1), R}, 'Size', [1 3]);
title('Hazy  |  DehazeNet  |  Reference');

% DehazeNet functions

function dehaze = run_cnn(im)
% Authors' DehazeNet code convMax replaced with imdilate for MATLAB
r0 = 50;
eps = 10^-3;
gray_I = rgb2gray(im);

% load pretrained weights
load dehaze
haze = im - 0.5;

% F1: feature extraction (conv + maxout)
f1 = convolution(haze, weights_conv1, biases_conv1);
F1 = [];
f1temp = reshape(f1, size(f1,1)*size(f1,2), size(f1,3));
for step = 1:4
    maxtemp = max(f1temp(:, (step*4-3):step*4), [], 2);
    F1 = [F1, maxtemp]; %#ok<AGROW>
end
F1 = reshape(F1, size(f1,1), size(f1,2), size(F1,2));

% F2: multi-scale mapping (3x3, 5x5, 7x7 filters)
F2 = zeros(size(F1,1), size(F1,2), 48);
F2(:,:,1:16)  = convolution(F1, weights_conv3x3, biases_conv3x3);
F2(:,:,17:32) = convolution(F1, weights_conv5x5, biases_conv5x5);
F2(:,:,33:48) = convolution(F1, weights_conv7x7, biases_conv7x7);

% F3: local extremum (7x7 max filter)
F3 = imdilate(F2, ones(7));

% F4: regression to transmission map t, clipped to [0,1]
F4 = min(max(convolution(F3, weights_ip, biases_ip), 0), 1);

% atmospheric light: brightest pixel among the lowest-t (haziest) 1%
sortdata = sort(F4(:), 'ascend');
idx = round(0.01 * length(sortdata));
val = sortdata(idx);
id_set = find(F4 <= val);
BrightPxls = gray_I(id_set);
iBright = BrightPxls >= max(BrightPxls);
id = id_set(iBright);
Itemp = reshape(im, size(im,1)*size(im,2), size(im,3));
A = mean(Itemp(id, :), 1);
A = reshape(A, 1, 1, 3);

% refine t with guided filter
F4 = guidedfilter(gray_I, F4, r0, eps);

% recover: J = (I - A)/t + A
J = bsxfun(@minus, im, A);
J = bsxfun(@rdivide, J, F4);
J = bsxfun(@plus, J, A);
dehaze = J;
end

function output_data = convolution(input_data, weights_conv, biases_conv)
% applies each learned filter to each input channel and adds the bias
weights_conv = double(weights_conv);
biases_conv = double(biases_conv);
hei = size(input_data,1);
wid = size(input_data,2);
[conv_channels, conv_patchsize2, conv_filters] = size(weights_conv);
conv_patchsize = sqrt(conv_patchsize2);

output_data = zeros(hei, wid, conv_filters);
for i = 1:conv_filters
    for j = 1:conv_channels
        conv_subfilter = reshape(weights_conv(j,:,i), conv_patchsize, conv_patchsize);
        output_data(:,:,i) = output_data(:,:,i) + imfilter(input_data(:,:,j), conv_subfilter, 'same', 'symmetric');
    end
    output_data(:,:,i) = output_data(:,:,i) + biases_conv(i);
end
end

function q = guidedfilter(I, p, r, eps)
% guided filter: smooths p while following the edges of guide image I
[hei, wid] = size(I);
N = boxfilter(ones(hei, wid), r);

mean_I  = boxfilter(I, r) ./ N;
mean_p  = boxfilter(p, r) ./ N;
mean_Ip = boxfilter(I.*p, r) ./ N;
cov_Ip  = mean_Ip - mean_I .* mean_p;

mean_II = boxfilter(I.*I, r) ./ N;
var_I   = mean_II - mean_I .* mean_I;

a = cov_Ip ./ (var_I + eps);
b = mean_p - a .* mean_I;

mean_a = boxfilter(a, r) ./ N;
mean_b = boxfilter(b, r) ./ N;

q = mean_a .* I + mean_b;
end

function imDst = boxfilter(imSrc, r)
% fast box filter (sum over a (2r+1)x(2r+1) window) using cumulative sums
[hei, wid] = size(imSrc);
imDst = zeros(size(imSrc));

% sum over rows
imCum = cumsum(imSrc, 1);
imDst(1:r+1, :) = imCum(1+r:2*r+1, :);
imDst(r+2:hei-r, :) = imCum(2*r+2:hei, :) - imCum(1:hei-2*r-1, :);
imDst(hei-r+1:hei, :) = repmat(imCum(hei, :), [r, 1]) - imCum(hei-2*r:hei-r-1, :);

% sum over columns
imCum = cumsum(imDst, 2);
imDst(:, 1:r+1) = imCum(:, 1+r:2*r+1);
imDst(:, r+2:wid-r) = imCum(:, 2*r+2:wid) - imCum(:, 1:wid-2*r-1);
imDst(:, wid-r+1:wid) = repmat(imCum(:, wid), [1, r]) - imCum(:, wid-2*r:wid-r-1);
end