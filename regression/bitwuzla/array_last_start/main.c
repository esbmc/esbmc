#ifndef EXTRA_WORD
#  define EXTRA_WORD 0u
#endif

static struct
{
  unsigned prefix;
  unsigned words[12];
  unsigned suffix;
} packet;

unsigned nondet_uint(void);

int main(void)
{
  unsigned i = nondet_uint();
  __ESBMC_assume(i < 12);
  unsigned *dst = packet.words;
  dst[i + EXTRA_WORD] = 1;
}
