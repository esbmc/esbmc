// #14391: goto-cc pads `struct str` with a member `$pad2` after `bytes`.
// `bytes` is still the last declared member, so its extent is that of the
// allocation.
#include <stdint.h>
#include <stdlib.h>

struct str
{
  size_t len;
  uint8_t bytes[1];
};

size_t nondet_size(void);

int main(void)
{
  size_t len = nondet_size();
  __CPROVER_assume(len >= 1 && len <= 8);
  struct str *s = malloc(sizeof(struct str) + len);
  __CPROVER_assume(s != NULL);
  s->len = len;
  s->bytes[len] = 0;
  return 0;
}
