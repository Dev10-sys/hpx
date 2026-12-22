//  Copyright (c) 2026 Dev10-sys
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Checks the stack sizes of functions the compiler proved never to suspend.
// The test is built with HPX_COMPILER_ANNOTATIONS, and
// stack_size_compiler_query.cpp stands for the compiler's pass plugin: it
// proves of every function that it never suspends. hpx::post then runs a
// function without a stack size of its own without a stack, where the default
// stack would be used, while a stack size of the function and a larger stack
// asked for by the caller win. Built by a compiler that can't load such a
// plugin, nothing is proven and the stack sizes stay as they are.

#include <hpx/execution.hpp>
#include <hpx/functional.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/thread.hpp>

#include <atomic>
#include <functional>
#include <utility>

// HPX's headers have to be compiled with HPX_COMPILER_ANNOTATIONS, a
// precompiled header without it would leave nothing to test
#if defined(__clang__) && !defined(_MSC_VER) &&                                \
    !defined(HPX_HAVE_CXX_MODULES) && !defined(HPX_HAVE_COMPILER_ANNOTATIONS)
#error "HPX_COMPILER_ANNOTATIONS did not reach the headers of HPX"
#endif

using hpx::threads::thread_stacksize;
using hpx::threads::detail::set_stack_size;

namespace {

#if defined(HPX_HAVE_COMPILER_ANNOTATIONS)
    constexpr bool proven = true;
#else
    constexpr bool proven = false;
#endif

    constexpr thread_stacksize proven_or(thread_stacksize const given)
    {
        return proven ? thread_stacksize::nostack : given;
    }

    void test_default_stacks()
    {
        auto const f = [] { return 6 * 7; };

        // the default stack, given or not yet known, isn't needed
        HPX_TEST(set_stack_size(thread_stacksize::default_, f) ==
            proven_or(thread_stacksize::default_));
        HPX_TEST(set_stack_size(thread_stacksize::unknown, f) ==
            proven_or(thread_stacksize::unknown));
    }

    void test_arguments()
    {
        auto const g = [](int i, double d) { return i * d; };
        HPX_TEST((set_stack_size<int, double>(thread_stacksize::default_, g) ==
            proven_or(thread_stacksize::default_)));

        // an argument given with std::ref is stored as a reference
        auto const by_reference = [](int& i) { ++i; };
        HPX_TEST(set_stack_size<int&>(thread_stacksize::default_,
                     by_reference) == proven_or(thread_stacksize::default_));

        // it isn't known what the thread runs without the arguments
        HPX_TEST(set_stack_size(thread_stacksize::default_, g) ==
            thread_stacksize::default_);

        // a generic function is asked about with its arguments only
        auto const generic = [](auto&&... ts) {
            static_assert(sizeof...(ts) == 1, "called with one argument");
        };
        HPX_TEST(set_stack_size<int>(thread_stacksize::default_, generic) ==
            proven_or(thread_stacksize::default_));
    }

    void test_larger_stacks_are_kept()
    {
        auto const f = [] { return 6 * 7; };

        // a larger stack is asked for on purpose, for deep recursion, and
        // the stack of the creating thread is a choice of the caller
        HPX_TEST(set_stack_size(thread_stacksize::medium, f) ==
            thread_stacksize::medium);
        HPX_TEST(set_stack_size(thread_stacksize::huge, f) ==
            thread_stacksize::huge);
        HPX_TEST(set_stack_size(thread_stacksize::current, f) ==
            thread_stacksize::current);
    }

    void test_stack_sizes_of_the_user_win()
    {
        auto const f = [] { return 6 * 7; };

        HPX_TEST(set_stack_size(thread_stacksize::default_,
                     hpx::threads::large_stack(f)) == thread_stacksize::large);
        HPX_TEST(set_stack_size(thread_stacksize::default_,
                     hpx::threads::no_stack(f)) == thread_stacksize::nostack);

        // a task size is no stack size
        HPX_TEST(set_stack_size(
                     thread_stacksize::default_, hpx::threads::nano_task(f)) ==
            proven_or(thread_stacksize::default_));
    }

    // a thread that runs code of its own after the function needs its stack
    void test_stacks_are_kept_for_more_than_the_function()
    {
        HPX_TEST(hpx::threads::detail::set_stack_size_keep_stack(
                     thread_stacksize::default_, [] { return 6 * 7; }) ==
            thread_stacksize::default_);
    }

    // the stack size of the thread hpx::post runs f on
    template <typename F, typename... Ts>
    thread_stacksize stack_size_of_post(F&& f, Ts&&... ts)
    {
        std::atomic<thread_stacksize> result(thread_stacksize::unknown);
        hpx::post(
            [&result, f = std::forward<F>(f)](auto const&... args) {
                f(args...);
                result.store(hpx::threads::get_self_stacksize_enum());
            },
            std::forward<Ts>(ts)...);
        hpx::util::yield_while(
            [&result] { return result.load() == thread_stacksize::unknown; });
        return result.load();
    }

    void test_post()
    {
        // hpx::post uses the default stack, hpx_main runs on a larger one
        constexpr thread_stacksize expected =
            proven_or(thread_stacksize::default_);

        HPX_TEST(stack_size_of_post([] {}) == expected);
        HPX_TEST(stack_size_of_post([](int) {}, 42) == expected);

        int value = 42;
        HPX_TEST(
            stack_size_of_post([](int const&) {}, std::ref(value)) == expected);
    }

    int hpx_main()
    {
        test_default_stacks();
        test_arguments();
        test_larger_stacks_are_kept();
        test_stack_sizes_of_the_user_win();
        test_stacks_are_kept_for_more_than_the_function();
        test_post();
        return hpx::local::finalize();
    }
}    // namespace

int main(int argc, char* argv[])
{
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv), 0);
    return hpx::util::report_errors();
}
