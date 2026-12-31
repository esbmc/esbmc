#include <cassert>

struct port
{
  unsigned m0, m1, m2, m3;
};
unsigned nondet_uint();
bool nondet_bool();

int main()
{
  port ports[2] = {};
  unsigned j = nondet_uint();
  __ESBMC_assume(j < 2);
  unsigned k = nondet_uint();
  bool first = nondet_bool();
  // `first` bounds no k, so its arm overlaps each inner one.
  (first    ? ports[j].m0
   : k == 1 ? ports[j].m1
   : k == 2 ? ports[j].m2
            : ports[j].m3) = 7;
  assert(ports[j].m0 == (first ? 7 : 0));
  assert(ports[j].m1 == (!first && k == 1 ? 7 : 0));
  assert(ports[j].m2 == (!first && k == 2 ? 7 : 0));
  assert(ports[j].m3 == (!first && k != 1 && k != 2 ? 7 : 0));
}
