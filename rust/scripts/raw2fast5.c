/* Write a multi-read fast5 from a raw dump (36-char read id, f32 offset, f32 scale, u64 n, n x i16), so
 * fast5 input can be tested. digitisation = 8192, range = scale * 8192, offset = pod5 calibration offset.
 * The last argument picks the signal storage: "plain" or "vbz" (filter 32020, needs HDF5_PLUGIN_PATH).
 * Build: gcc -O2 raw2fast5.c -I$H/include -L$H/lib -lhdf5 -o raw2fast5   (H = hdf5 1.8.14 prefix)
 * Run:   raw2fast5 can.raw can.fast5 plain */
#include <hdf5.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fattr(hid_t g, const char *name, float v) {
	hid_t s = H5Screate(H5S_SCALAR);
	hid_t a = H5Acreate2(g, name, H5T_IEEE_F64LE, s, H5P_DEFAULT, H5P_DEFAULT);
	double d = v;
	H5Awrite(a, H5T_NATIVE_DOUBLE, &d);
	H5Aclose(a);
	H5Sclose(s);
}

int main(int argc, char **argv) {
	if (argc != 4) return 1;
	FILE *in = fopen(argv[1], "rb");
	if (!in) return 1;
	int vbz = strcmp(argv[3], "vbz") == 0;
	hid_t f = H5Fcreate(argv[2], H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
	char id[37] = {0};
	float off, scale;
	unsigned long long n;
	while (fread(id, 1, 36, in) == 36) {
		fread(&off, 4, 1, in);
		fread(&scale, 4, 1, in);
		fread(&n, 8, 1, in);
		short *s = malloc(n * sizeof(short));
		fread(s, 2, n, in);
		char path[128];
		snprintf(path, sizeof path, "/read_%s", id);
		hid_t g = H5Gcreate2(f, path, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
		hid_t ch = H5Gcreate2(g, "channel_id", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
		fattr(ch, "digitisation", 8192.0f);
		fattr(ch, "offset", off);
		fattr(ch, "range", scale * 8192.0f);
		H5Gclose(ch);
		hid_t raw = H5Gcreate2(g, "Raw", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
		hsize_t dims[1] = {n};
		hid_t sp = H5Screate_simple(1, dims, NULL);
		hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
		if (vbz) {
			hsize_t chunk[1] = {n < 100000 ? n : 100000};
			unsigned int cd[4] = {0, 2, 1, 1};
			H5Pset_chunk(dcpl, 1, chunk);
			if (H5Pset_filter(dcpl, 32020, H5Z_FLAG_MANDATORY, 4, cd) < 0) return 2;
		}
		hid_t d = H5Dcreate2(raw, "Signal", H5T_STD_I16LE, sp, H5P_DEFAULT, dcpl, H5P_DEFAULT);
		if (d < 0 || H5Dwrite(d, H5T_NATIVE_SHORT, H5S_ALL, H5S_ALL, H5P_DEFAULT, s) < 0) return 3;
		H5Dclose(d);
		H5Pclose(dcpl);
		H5Sclose(sp);
		H5Gclose(raw);
		H5Gclose(g);
		free(s);
	}
	H5Fclose(f);
	fclose(in);
	return 0;
}
