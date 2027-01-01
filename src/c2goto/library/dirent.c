#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <dirent.h>
#  include <stdlib.h>

_Bool __ESBMC_sv_comp(void);
// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* What a DIR is here. The entries of a directory are not modelled. An entry
 * lasts until the next readdir() or closedir() of its stream. */
struct __esbmc_dir
{
  int fd;
  struct dirent entry;
};

DIR *fdopendir(int fd)
{
__ESBMC_HIDE:;
  if (fd < 0 || nondet_bool())
  {
    __ESBMC_fail_errno();
    return NULL;
  }
  /* As fopen: a program that never closes the stream must not trip the
   * memory-leak checks of SV-COMP. */
  static struct __esbmc_dir shared;
  struct __esbmc_dir *dir =
    __ESBMC_sv_comp() ? &shared : malloc(sizeof(struct __esbmc_dir));
  if (dir)
    dir->fd = fd;
  return (DIR *)dir;
}

DIR *opendir(const char *name)
{
__ESBMC_HIDE:;
  (void)*name;
  return fdopendir(nondet_int());
}

struct dirent *readdir(DIR *stream)
{
__ESBMC_HIDE:;
  struct __esbmc_dir *dir = (struct __esbmc_dir *)stream;
  struct dirent any;
  size_t len = nondet_ulong();
  __ESBMC_assume(len >= 1 && len < sizeof(any.d_name));
  __ESBMC_assume(any.d_name[0] != 0);
  any.d_name[len] = 0;
  dir->entry = any;
  if (nondet_bool())
  {
    // errno tells a failure from the end of the entries.
    if (nondet_bool())
      __ESBMC_fail_errno();
    return NULL;
  }
  return &dir->entry;
}

int dirfd(DIR *stream)
{
__ESBMC_HIDE:;
  return ((struct __esbmc_dir *)stream)->fd;
}

long telldir(DIR *stream)
{
__ESBMC_HIDE:;
  (void)((struct __esbmc_dir *)stream)->fd;
  return nondet_long();
}

void seekdir(DIR *stream, long position)
{
__ESBMC_HIDE:;
  (void)((struct __esbmc_dir *)stream)->fd;
}

void rewinddir(DIR *stream)
{
__ESBMC_HIDE:;
  (void)((struct __esbmc_dir *)stream)->fd;
}

int closedir(DIR *stream)
{
__ESBMC_HIDE:;
  if (!__ESBMC_sv_comp())
    free(stream);
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  return 0;
}
#endif
