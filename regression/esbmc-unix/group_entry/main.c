#include <assert.h>
#include <grp.h>
#include <stddef.h>
#include <string.h>
#include <sys/types.h>

int main(void)
{
  struct group *group = getgrgid(7);
  if (group)
  {
    assert(group->gr_gid == 7);
    (void)group->gr_name[0];
  }
  group = getgrnam("staff");
  if (group)
    assert(strcmp(group->gr_name, "staff") == 0);

  char buf[16];
  struct group entry, *result;
  int error = getgrgid_r(7, &entry, buf, sizeof(buf), &result);
  if (!error && result)
  {
    assert(result == &entry && entry.gr_gid == 7);
    assert(entry.gr_name >= buf && entry.gr_name < buf + sizeof(buf));
  }
  return 0;
}
