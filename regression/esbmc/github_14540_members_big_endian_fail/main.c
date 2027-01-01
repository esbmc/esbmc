#include <assert.h>
#include <stddef.h>

struct inner
{
  short s;
  _Bool on;
  signed char c;
};

struct outer
{
  struct outer *next;
  unsigned char tag;
  struct inner in[2];
  unsigned word;
  char text[3];
};

struct outer g = {0, 7, {{0x0102, 1, -3}, {0x0304, 0, 5}}, 0xa1b2c3d4, "xy"};

int main(void)
{
  struct outer *p = &g;
  for (unsigned i = 0; i < 1; i++)
  {
    unsigned char *b = (unsigned char *)&p[i];
    assert(p[i].tag == 7 && p[i].in[i].on && !p[i].in[i + 1].on);
    assert(p[i].in[i].c == -3 && p[i].text[i + 1] == 'y');
    assert(b[offsetof(struct outer, in) + 3] == 253);
    assert(b[offsetof(struct outer, in) + 5] == 0x04);
    assert(b[offsetof(struct outer, word)] == 0xa1);
    assert(b[offsetof(struct outer, word) + 1] == 0xc3);
  }
  return 0;
}
