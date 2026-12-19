# Applied after GoogleTest discovery, when the individual tests exist.
if(vegam_tests_TESTS)
  foreach(thread_test IN ITEMS Concurrency.SharedConstraintsMatchSerialResults
                               Log.DeliversMessagesAtHandlerLevel)
    list(FIND vegam_tests_TESTS "${thread_test}" thread_index)
    if(thread_index EQUAL -1)
      message(FATAL_ERROR "Missing ThreadSanitizer test ${thread_test}")
    endif()
    set_tests_properties("${thread_test}" PROPERTIES LABELS tsan)
  endforeach()
  list(FIND vegam_tests_TESTS Robustness.LongPathLimitEnforcementCost timing_index)
  if(NOT timing_index EQUAL -1)
    set_tests_properties(Robustness.LongPathLimitEnforcementCost
      PROPERTIES LABELS performance RUN_SERIAL TRUE)
  endif()
  # Start the heaviest tests first so `ctest --parallel` does not tail-stall.
  foreach(entry IN ITEMS
      "LimitGuarantees.LocalResolvesPreserveLimitsAndDuration:200"
      "LimitGuarantees.LocalResolvesUseNoMoreProgramsThanWholePath:150"
      "Robustness.BlendedWaypointsRespectLimitsAtEveryTolerance:140"
      "Robustness.TightensTorqueInRemainingGravityHeadroom:120"
      "Robustness.DefaultGridPreservesDurationAndFinerGridsNeverLoseTime:120"
      "Robustness.LimitCheckDetectsSubsampleBlends:120")
    string(REPLACE ":" ";" pair "${entry}")
    list(GET pair 0 slow_test)
    list(GET pair 1 slow_cost)
    list(FIND vegam_tests_TESTS "${slow_test}" slow_index)
    if(NOT slow_index EQUAL -1)
      set_tests_properties("${slow_test}" PROPERTIES COST "${slow_cost}")
    endif()
  endforeach()
endif()
