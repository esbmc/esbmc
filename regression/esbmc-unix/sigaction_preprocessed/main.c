/* A preprocessed <signal.h>, whose struct sigaction is not the model's. */
typedef struct
{
  int si_signo;
} siginfo_t;

#ifdef __APPLE__
union __sigaction_u
{
  void (*__sa_handler)(int);
  void (*__sa_sigaction)(int, siginfo_t *, void *);
};
struct sigaction
{
  union __sigaction_u __sigaction_u;
  unsigned int sa_mask;
  int sa_flags;
};
#else
struct sigaction
{
  union
  {
    void (*sa_handler)(int);
    void (*sa_sigaction)(int, siginfo_t *, void *);
  } __sigaction_handler;
  struct
  {
    unsigned long __val[16];
  } sa_mask;
  int sa_flags;
  void (*sa_restorer)(void);
};
#endif

extern int sigaction(int, const struct sigaction *, struct sigaction *);

int main(void)
{
  struct sigaction act = {0}, old;
  act.sa_flags = 4;
  int r = sigaction(2, &act, &old);
  __ESBMC_assert(r == 0 || r == -1, "result of sigaction");
  __ESBMC_assert(act.sa_flags == 4, "act is not written");
  return 0;
}
