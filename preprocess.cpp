/**
 *  test_preproc.cpp
 *  单文件可执行 + 最小自检
 *  g++ -std=c++17 -O2 test_preproc.cpp -lkupl -lgdal -o test_preproc
 */
#include <kupl.h>
#include <gdal_priv.h>
#include <cpl_conv.h>
#include <cpl_string.h>

#include <iostream>
#include <vector>
#include <random>
#include <cstring>
#include <fstream>
#include <memory>
#include <cmath>

/* -------------------- 参数 -------------------- */
struct Args {
    std::string inImg;
    std::string outDir{"./"};
    int         tileSize{256};
    uint64_t    seed{20251211};
    bool        selfTest{true};   // 内置自检开关
};

static Args ParseArgs(int argc, char* argv[])
{
    Args a;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-i") == 0 && i + 1 < argc) a.inImg = argv[++i];
        else if (std::strcmp(argv[i], "-o") == 0 && i + 1 < argc) a.outDir = argv[++i];
        else if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc) a.tileSize = std::stoi(argv[++i]);
        else if (std::strcmp(argv[i], "-s") == 0 && i + 1 < argc) a.seed = std::stoull(argv[++i]);
        else if (std::strcmp(argv[i], "--no-test") == 0) a.selfTest = false;
    }
    if (a.inImg.empty()) {
        std::fprintf(stderr,
                     "Usage: %s -i input.tif -o outDir/ [-t 256] [-s 20251211] [--no-test]\n", argv[0]);
        std::exit(EXIT_FAILURE);
    }
    return a;
}

/* -------------------- GDAL 助手 -------------------- */
static GDALDataset* CreateOutputDS(const std::string& path,
                                   int nx, int ny,
                                   double geo[6], const char* proj)
{
    GDALDriver* drv = GetGDALDriverManager()->GetDriverByName("GTiff");
    char** opts = nullptr;
    opts = CSLSetNameValue(opts, "COMPRESS", "LZW");
    opts = CSLSetNameValue(opts, "BIGTIFF", "IF_SAFER");
    GDALDataset* ds = drv->Create(path.c_str(), nx, ny, 1, GDT_Byte, opts);
    CSLDestroy(opts);
    if (ds) {
        ds->SetGeoTransform(geo);
        ds->SetProjection(proj);
    }
    return ds;
}

/* -------------------- 掩膜 -------------------- */
static GDALDataset* BuildMask(GDALRasterBand* lulcBand, int w, int h, uint8_t& ndMaskVal)
{
    ndMaskVal = 0;
    GDALDriver* memDrv = GetGDALDriverManager()->GetDriverByName("MEM");
    GDALDataset* maskDS = memDrv->Create("", w, h, 1, GDT_Byte, nullptr);
    GDALRasterBand* maskBand = maskDS->GetRasterBand(1);
    maskBand->SetNoDataValue(ndMaskVal);
    maskBand->Fill(1);               // 默认全有效

    int ndataValid = 0;
    double ndValue = lulcBand->GetNoDataValue(&ndataValid);
    if (ndataValid) {
        std::vector<uint8_t> line(w);
        for (int y = 0; y < h; ++y) {
            lulcBand->RasterIO(GF_Read, 0, y, w, 1, line.data(), w, 1, GDT_Byte, 0, 0);
            for (int x = 0; x < w; ++x)
                if (line[x] == ndValue) line[x] = ndMaskVal;
            maskBand->RasterIO(GF_Write, 0, y, w, 1, line.data(), w, 1, GDT_Byte, 0, 0);
        }
    }
    return maskDS;
}

/* -------------------- 参数模板 -------------------- */
static void WriteParamTemplate(const std::string& dir)
{
    std::ofstream ofs(dir + "/landExpParam.ini");
    ofs << "# 邻域权重 3x3 中心=0\n"
           "neighWeight = 0.5 1.0 0.5  1.0 0.0 1.0  0.5 1.0 0.5\n"
           "# 转移矩阵（按类型顺序展开）\n"
           "transMatrix = 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1\n"
           "# 动态惯性初值\n"
           "inertialInit = 1.0 1.0 1.0 1.0\n"
           "# 随机层种子\n"
           "randSeed = " << dir << "/inputRandom*.tif 元数据内\n";
}

/* -------------------- KUPL 并行核 -------------------- */
struct RandomCtx {
    int w, h;
    uint64_t seed;
    GDALRasterBand *b0, *b1, *b2, *mask;
    uint8_t ndVal;
};

static void RandomKernel(kupl_nd_range_t* range, void* args, int tid, int tnum)
{
    (void)tnum;
    RandomCtx* ctx = static_cast<RandomCtx*>(args);
    const size_t y0 = range->nd_range[0].lower;
    const size_t y1 = range->nd_range[0].upper;
    const size_t x0 = range->nd_range[1].lower;
    const size_t x1 = range->nd_range[1].upper;

    std::vector<uint8_t> line(ctx->w), maskLine(ctx->w);
    std::mt19937_64 rng;
    std::uniform_int_distribution<int> dist(0, 255);

    for (size_t y = y0; y < y1; ++y) {
        if (ctx->mask)
            ctx->mask->RasterIO(GF_Read, 0, y, ctx->w, 1, maskLine.data(), ctx->w, 1, GDT_Byte, 0, 0);
        else
            std::fill(maskLine.begin(), maskLine.end(), 1);

        rng.seed(ctx->seed + y * ctx->w + x0);
        for (size_t x = x0; x < x1; ++x)
            line[x] = (maskLine[x] == ctx->ndVal) ? 0 : static_cast<uint8_t>(dist(rng));

        ctx->b0->RasterIO(GF_Write, x0, y, x1 - x0, 1, line.data() + x0, x1 - x0, 1, GDT_Byte, 0, 0);
        ctx->b1->RasterIO(GF_Write, x0, y, x1 - x0, 1, line.data() + x0, x1 - x0, 1, GDT_Byte, 0, 0);
        ctx->b2->RasterIO(GF_Write, x0, y, x1 - x0, 1, line.data() + x0, x1 - x0, 1, GDT_Byte, 0, 0);
    }
}

/* -------------------- 自检 -------------------- */
static bool ChiSquareUniform(const std::vector<int>& freq)
{
    const int k = freq.size();
    const int n = std::accumulate(freq.begin(), freq.end(), 0);
    if (n < 1000) return true; // 样本太少不测
    double exp = double(n) / k;
    double chi = 0.0;
    for (int f : freq) {
        double d = f - exp;
        chi += d * d / exp;
    }
    // 临界值 α=0.05, df=k-1=255 => ≈ 293
    return chi < 293.0;
}

static int SelfTest(const Args& args, int w, int h, GDALRasterBand* maskBand, uint8_t ndVal)
{
    std::cout << "[SelfTest] Start ...\n";
    auto testFile = [&](const std::string& fname) {
        GDALDataset* ds = static_cast<GDALDataset*>(GDALOpen(fname.c_str(), GA_ReadOnly));
        if (!ds) { std::cerr << "Missing " << fname << "\n"; return 1; }
        GDALRasterBand* b = ds->GetRasterBand(1);
        std::vector<uint8_t> line(w);
        std::vector<int> hist(256, 0);
        int badCount = 0;
        for (int y = 0; y < h; ++y) {
            b->RasterIO(GF_Read, 0, y, w, 1, line.data(), w, 1, GDT_Byte, 0, 0);
            if (maskBand) {
                std::vector<uint8_t> m(w);
                maskBand->RasterIO(GF_Read, 0, y, w, 1, m.data(), w, 1, GDT_Byte, 0, 0);
                for (int x = 0; x < w; ++x) {
                    if (m[x] == ndVal && line[x] != 0) ++badCount;
                    if (m[x] != ndVal) hist[line[x]]++;
                }
            } else {
                for (int x = 0; x < w; ++x) hist[line[x]]++;
            }
        }
        GDALClose(ds);
        bool passChi = ChiSquareUniform(hist);
        std::cout << "  " << fname << (passChi ? " PASS" : " FAIL") << " uniform, "
                  << "nodata mismatch=" << badCount << "\n";
        return (passChi && badCount == 0) ? 0 : 1;
    };
    int rc = 0;
    rc += testFile(args.outDir + "/inputRandom0.tif");
    rc += testFile(args.outDir + "/inputRandom1.tif");
    rc += testFile(args.outDir + "/inputRandom2.tif");
    return rc;
}

/* -------------------- 主流程 -------------------- */
int main(int argc, char* argv[])
{
    kupl_init();
    GDALAllRegister();
    Args args = ParseArgs(argc, argv);

    /* 打开输入 */
    GDALDataset* poDS = static_cast<GDALDataset*>(GDALOpenShared(args.inImg.c_str(), GA_ReadOnly));
    if (!poDS) { std::cerr << "Cannot open " << args.inImg << "\n"; return 1; }
    int w = poDS->GetRasterXSize();
    int h = poDS->GetRasterYSize();
    double geo[6] = {}; poDS->GetGeoTransform(geo);
    const char* proj = poDS->GetProjectionRef();
    GDALRasterBand* lulcBand = poDS->GetRasterBand(1);

    /* 掩膜 */
    uint8_t ndMaskVal;
    std::unique_ptr<GDALDataset, decltype(&GDALClose)> maskDS(
        BuildMask(lulcBand, w, h, ndMaskVal), GDALClose);

    /* 创建输出 */
    auto make = [&](const std::string& name) {
        return std::unique_ptr<GDALDataset, decltype(&GDALClose)>(
            CreateOutputDS(args.outDir + "/" + name, w, h, geo, proj), GDALClose);
    };
    auto r0 = make("inputRandom0.tif");
    auto r1 = make("inputRandom1.tif");
    auto r2 = make("inputRandom2.tif");
    if (!r0 || !r1 || !r2) { std::cerr << "Create output failed\n"; return 1; }

    /* 写种子 */
    auto writeSeed = [&](GDALDataset& ds) {
        ds.SetMetadataItem("RAND_SEED", std::to_string(args.seed).c_str(), "");
    };
    writeSeed(*r0); writeSeed(*r1); writeSeed(*r2);

    /* KUPL 并行生成 */
    RandomCtx ctx{w, h, args.seed,
                  r0->GetRasterBand(1), r1->GetRasterBand(1), r2->GetRasterBand(1),
                  maskDS->GetRasterBand(1), ndMaskVal};
    kupl_nd_range_t range;
    KUPL_2D_RANGE_INIT(range, 0, h, args.tileSize, 0, w, args.tileSize);
    kupl_parallel_for_desc_t desc{
        .range = &range,
        .concurrency = KUPLConcurrencyAuto,
        .egroup = nullptr,
        .policy = KUPL_LOOP_POLICY_DYNAMIC
    };
    kupl_parallel_for(&desc, RandomKernel, &ctx);

    /* 参数模板 */
    WriteParamTemplate(args.outDir);

    /* 自检 */
    int rc = 0;
    if (args.selfTest)
        rc = SelfTest(args, w, h, maskDS->GetRasterBand(1), ndMaskVal);

    GDALClose(poDS);
    kupl_finalize();
    return rc;
}