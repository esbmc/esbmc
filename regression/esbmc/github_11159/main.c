/* #11159: handles are uintptr_t casts of pool addresses. Unless comparing two
 * such addresses folds, virt_read becomes a spurious target of its own backend
 * read and symex recurses to the unwind bound. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct entity entity_t;
typedef struct
{
  int (*read)(entity_t *, uint8_t *, size_t);
} funcs_t;
typedef struct
{
  const funcs_t *funcs;
} dev_t;
struct entity
{
  dev_t *dev;
  uintptr_t info;
};

static entity_t pool[4];
static entity_t *map[4];
static uint8_t img[16];
static size_t pos;
unsigned char nondet_uchar(void);

static uintptr_t io_open(dev_t *d)
{
  for (unsigned i = 0; i < 4; i++)
    if (map[i] == NULL)
    {
      map[i] = &pool[i];
      pool[i].dev = d;
      pool[i].info = (uintptr_t)&pos;
      return (uintptr_t)map[i];
    }
  return 0;
}

static int io_read(uintptr_t h, uint8_t *dst, size_t len)
{
  entity_t *e = (entity_t *)h;
  return e->dev->funcs->read(e, dst, len);
}

static void io_close(uintptr_t h)
{
  for (unsigned i = 0; i < 4; i++)
    if ((uintptr_t)map[i] == h)
    {
      map[i] = NULL;
      break;
    }
}

static int mem_read(entity_t *e, uint8_t *dst, size_t len)
{
  size_t *p = (size_t *)e->info;
  if (*p + len > sizeof(img))
    return -1;
  memcpy(dst, img + *p, len);
  *p += len;
  return 0;
}

static const funcs_t mem_funcs = {mem_read};
static dev_t mem_dev = {&mem_funcs};

static int virt_read(entity_t *e, uint8_t *dst, size_t len)
{
  uintptr_t b = io_open(&mem_dev);
  int r = io_read(b, dst, len);
  io_close(b);
  return r;
}

static const funcs_t virt_funcs = {virt_read};
static dev_t virt_dev = {&virt_funcs};

int main(void)
{
  uint8_t out[8];
  for (unsigned i = 0; i < sizeof(img); i++)
    img[i] = nondet_uchar();
  for (int k = 0; k < 2; k++)
  {
    uintptr_t h = io_open(&virt_dev);
    io_read(h, out, sizeof(out));
    io_close(h);
  }
  return 0;
}
