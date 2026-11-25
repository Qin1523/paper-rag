# 评测集审阅表(阶段 7 草稿,待人工确认)

共 46 题,覆盖 27 篇论文。请逐条确认:答案确实在该论文里、关键词可靠。

“特异性”= gold 论文中含任一关键词的 c400 块占比(越低越好);“他篇”= 同时含全部关键词的其他论文数。

| qid | 问题 | gold 论文 | 关键词 | 建议页 | 特异性 | 他篇 | 提示 |
|---|---|---|---|---|---:|---:|---|
| q01 | In bundle adjustment, which elimination step lets you solve for the cameras first by removing the 3D point parameters from the normal equations? | 2000_Triggs_BundleAdjustment | Schur complement; reduced camera system | [23, 25, 34] | 8% | 1 |  |
| q02 | Why is it risky to treat any bell-shaped error distribution as Gaussian when fitting, and which heavy-tailed distribution is used to illustrate the problem? | 2000_Triggs_BundleAdjustment | Cauchy; outliers | [10, 11] | 13% | 2 |  |
| q03 | What does gauge freedom mean in bundle adjustment, and why does it make the Hessian singular? | 2000_Triggs_BundleAdjustment | gauge freedom; rank deficiency | [4, 37, 38] | 6% | 0 |  |
| q04 | How does COLMAP's incremental SfM score candidate images when deciding which one to register next? | 2016_Schonberger_SfMRevisited | Next Best View; multi-resolution | [4] | 23% | 0 |  |
| q05 | How does Structure-from-Motion Revisited detect image pairs that only share watermarks, timestamps or frames? | 2016_Schonberger_SfMRevisited | watermarks; WTF | [3, 10] | 5% | 0 |  |
| q06 | How are features from several source views turned into a single cost volume in MVSNet? | 2018_Yao_MVSNet | differentiable homography; variance-based | [1, 2] | 14% | 0 |  |
| q07 | After the initial depth map is inferred, how does MVSNet improve depth along object boundaries? | 2018_Yao_MVSNet | depth residual; image matting | [8] | 6% | 0 |  |
| q08 | How does SuperGlue let a keypoint remain unmatched when it is occluded or not repeatable? | 2019_Sarlin_SuperGlue | dustbin; unmatched | [4] | 11% | 0 |  |
| q09 | Which iterative algorithm does SuperGlue use to solve its differentiable partial assignment? | 2019_Sarlin_SuperGlue | Sinkhorn; optimal transport | [1, 5, 18] | 23% | 1 |  |
| q10 | How many frequency bands does the original NeRF use when encoding 3D positions, and how many for viewing directions? | 2020_Mildenhall_NeRF | L = 10; L = 4 | [8] | 2% | 1 |  |
| q11 | How does NeRF use two networks to spend more samples near visible content along each ray? | 2020_Mildenhall_NeRF | hierarchical volume sampling; coarse network | [8] | 9% | 0 |  |
| q12 | How does NeRF in the Wild model per-photo changes in lighting, exposure and post-processing? | 2020_Martin-Brualla_NeRF-W | Generative Latent Optimization; appearance embedding | [2] | 36% | 1 | 关键词偏泛:36% 的 c400 块含关键词 |
| q13 | How does NeRF-W keep pedestrians and other moving occluders from corrupting the static scene? | 2020_Martin-Brualla_NeRF-W | transient head; uncertainty field | [2, 4, 5] | 7% | 0 |  |
| q14 | How does pixelNeRF condition the radiance field on input images so it can generalize to new scenes from one or few views? | 2020_Yu_pixelNeRF | feature volume; view space | [3, 4] | 18% | 0 |  |
| q15 | Instead of an infinitesimally thin ray, what shape does Mip-NeRF cast per pixel, and how does it encode the region covered by each sample? | 2021_Barron_Mip-NeRF | integrated positional encoding; multivariate Gaussian | [5] | 19% | 1 |  |
| q16 | How does Mip-NeRF 360 space the samples along each ray so that they complement its scene contraction? | 2021_Barron_Mip-NeRF360 | linearly in disparity; normalized ray distance | [4] | 5% | 0 |  |
| q17 | Why does Mip-NeRF 360 replace mip-NeRF's axis-aligned encoding of Gaussians with a different basis, and what is that basis built from? | 2021_Barron_Mip-NeRF360 | off-axis IPE; icosahedron | [11] | 3% | 0 |  |
| q18 | Why does Mip-NeRF 360 additionally report color-corrected metrics on the Tanks and Temples scenes? | 2021_Barron_Mip-NeRF360 | color corrected; Tanks and Temples | [18] | 10% | 0 |  |
| q19 | How does Zip-NeRF approximate a conical frustum when querying a grid-based model, so that it stays anti-aliased? | 2023_Barron_Zip-NeRF | multisampling; hexagonal | [3] | 27% | 0 |  |
| q20 | What is z-aliasing in Zip-NeRF, and how is the loss between proposal levels changed to fix it? | 2023_Barron_Zip-NeRF | z-aliasing; interlevel | [8] | 21% | 0 |  |
| q21 | How does Instant-NGP deal with hash collisions in its multiresolution hash table without explicit collision handling? | 2022_Mueller_Instant-NGP | hash collisions; gradients | [5] | 23% | 0 |  |
| q22 | Besides NeRF, which other tasks are used to demonstrate the multiresolution hash encoding? | 2022_Mueller_Instant-NGP | gigapixel; signed distance | [6] | 25% | 0 |  |
| q23 | What does Plenoxels store at each voxel in place of a neural network, and how are values between voxels obtained? | 2021_Yu_Plenoxels | spherical harmonic; trilinear | [3] | 36% | 3 | 关键词偏泛:36% 的 c400 块含关键词 |
| q24 | Which regularizers does Plenoxels add to its reconstruction loss? | 2021_Yu_Plenoxels | total variation; sparsity prior | [1, 3, 4] | 9% | 0 |  |
| q25 | How does TensoRF factorize the 4D radiance field tensor, and which of its two decompositions is more compact? | 2022_Chen_TensoRF | vector-matrix; CP decomposition | [1, 5, 6] | 20% | 0 |  |
| q26 | Which existing techniques are combined in the nerfstudio default method, nerfacto? | 2023_Tancik_Nerfstudio | nerfacto; scene contraction | [6] | 38% | 0 | 关键词偏泛:38% 的 c400 块含关键词 |
| q27 | Why does BARF anneal the frequency bands of the positional encoding while jointly optimizing camera poses? | 2021_Lin_BARF | coarse-to-fine; bundle-adjusting | [2, 5, 8] | 29% | 2 |  |
| q28 | Which synthetic dataset does NeRF-- introduce to study how well camera parameters can be recovered? | 2021_Wang_NeRF-- | BLEFF; Blender Forward-Facing | [5] | 34% | 0 | 关键词偏泛:34% 的 c400 块含关键词 |
| q29 | How does Depth-supervised NeRF use the sparse points that SfM produces for free? | 2021_Deng_DS-NeRF | KL divergence; reprojection error | [2, 4] | 16% | 0 |  |
| q30 | How does Block-NeRF combine the outputs of several block models for a target view, and how are their colors made consistent? | 2022_Tancik_Block-NeRF | appearance matching; inverse distance | [6] | 15% | 0 |  |
| q31 | How does Mega-NeRF partition training pixels among its submodules? | 2021_Turki_Mega-NeRF | centroid; spatial cells | [4] | 18% | 0 |  |
| q32 | Why does NeuS need a new weight function to render an SDF with volume rendering, and which two properties should that function have? | 2021_Wang_NeuS | unbiased; occlusion-aware | [4] | 15% | 0 |  |
| q33 | Which two ingredients let Neuralangelo recover detailed surfaces with hash-grid SDFs? | 2023_Li_Neuralangelo | numerical gradient; coarse-to-fine | [4] | 33% | 0 | 关键词偏泛:33% 的 c400 块含关键词 |
| q34 | How is each 3D Gaussian's anisotropic covariance parameterized so that it stays valid during optimization? | 2023_Kerbl_3DGS | quaternion; scaling | [13] | 8% | 1 |  |
| q35 | How does the 3D Gaussian Splatting rasterizer order splats for alpha blending? | 2023_Kerbl_3DGS | radix sort; tile | [6] | 25% | 0 |  |
| q36 | Which two regularization terms does 2D Gaussian Splatting add to improve geometry? | 2024_Huang_2DGS | depth distortion; normal consistency | [5, 7] | 22% | 0 |  |
| q37 | How does 2DGS compute where a camera ray hits a flat Gaussian disk? | 2024_Huang_2DGS | ray-splat intersection; homogeneous | [4] | 22% | 0 |  |
| q38 | In LoFTR, how is the coarse-level confidence matrix computed and filtered into matches? | 2021_Sun_LoFTR | dual-softmax; mutual nearest neighbor | [5] | 22% | 0 |  |
| q39 | Why does LoFTR use a linear transformer instead of vanilla attention? | 2021_Sun_LoFTR | linear transformer; complexity | [4] | 8% | 0 |  |
| q40 | In which coordinate frame does DUSt3R express the two point clouds it predicts for an image pair? | 2023_Wang_DUSt3R | same coordinate frame; common coordinate frame | [4] | 5% | 0 |  |
| q41 | How does DUSt3R merge pairwise predictions when more than two images are given? | 2023_Wang_DUSt3R | global alignment; pairwise | [5, 7, 14] | 16% | 1 |  |
| q42 | How does MASt3R make dense matching of its descriptors fast enough for high-resolution images? | 2024_Leroy_MASt3R | fast reciprocal matching; coarse-to-fine | [5] | 24% | 0 |  |
| q43 | Which step does GLOMAP use to estimate camera positions and 3D points jointly instead of separate translation averaging? | 2024_Pan_GLOMAP | global positioning; camera positions and 3D structure | [2, 7, 14] | 24% | 0 |  |
| q44 | On which benchmarks is GLOMAP compared against COLMAP and other global SfM systems? | 2024_Pan_GLOMAP | ETH3D; LaMAR | [12, 20] | 26% | 0 |  |
| q45 | When pixelNeRF receives several input views, how are the per-view intermediate features combined? | 2020_Yu_pixelNeRF | average pooling; multiple input views | [4] | 4% | 0 |  |
| q46 | Which mobile capture apps can nerfstudio import data from? | 2023_Tancik_Nerfstudio | Polycam; Record3D | [1, 2, 4] | 11% | 0 |  |
