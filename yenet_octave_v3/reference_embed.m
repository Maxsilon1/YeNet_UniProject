function actual_bpp = reference_embed(input_path, output_path, method, payload, seed)
x = imread(input_path);
assert(isa(x,'uint8') && ismatrix(x));
assert(isscalar(seed) && seed >= 0 && seed <= 2^32-1 && seed == fix(seed));
global YENET_REFERENCE_ENTROPY;
YENET_REFERENCE_ENTROPY = NaN;
rng(seed,'twister');
switch method
    case 'wow'
        params.p = -1;
        y = WOW(x,payload,params);
    case 's_uniward'
        y = S_UNIWARD(input_path,payload);
    case 'hill'
        y = HILL(input_path,payload);
    otherwise
        error('Unknown method');
end
actual_bpp = YENET_REFERENCE_ENTROPY;
assert(isscalar(actual_bpp) && isfinite(actual_bpp) && abs(actual_bpp-payload) <= payload/1000, 'Invalid entropy');
assert(isequal(size(x),size(y)));
assert(all(isfinite(y(:))) && all(y(:)>=0 & y(:)<=255), 'Invalid pixel range');
assert(all(y(:)==fix(y(:))));
d = double(y)-double(x);
assert(all(abs(d(:))<=1) && any(d(:)~=0), 'Invalid pair');
imwrite(uint8(y),output_path);
end
