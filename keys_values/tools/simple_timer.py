# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import time


class SimpleTimer:
    def __init__(self):
        self._start = None
        self._cum_seconds = 0

    def is_running(self) -> bool:
        return self._start is not None

    def start(self):
        if self.is_running():
            raise IndexError("Timer already started")
        self._start = time.perf_counter()

    def stop(self) -> float:
        if not self.is_running():
            raise IndexError("Timer not started")
        elapsed = time.perf_counter() - self._start
        self._start = None
        self._cum_seconds += elapsed
        return self._cum_seconds

    def cum_seconds(self) -> float:
        if not self.is_running():
            current = 0
        else:
            current = time.perf_counter() - self._start
        return current + self._cum_seconds

    def reset(self) -> None:
        self._start = None
        self._cum_seconds = 0
